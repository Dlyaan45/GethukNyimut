"""Antarmuka Streamlit untuk AMAS-CV: inspeksi singkong, penggorengan, dan adonan."""
import hashlib
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from amas import __version__, ui
from amas.alert import frying_alert_wav
from amas.cassava import analyze as analyze_cassava
from amas.config import CALIB_FILE, load_config, reset_config, save_config
from amas.dataset_manager import (
    MODULE_CLASSES,
    add_labeled_image,
    dataset_stats,
    delete_item,
    export_dataset_zip,
    list_dataset_items,
    read_log,
    save_confirmation,
    set_item_label,
)
from amas.dough import analyze as analyze_dough
from amas.frying import FryingMonitor, analyze_frame
from amas.ml import load_model, train_module
from amas.vision import assess_quality

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
LEVEL_TEXT = {"ok": "BAIK/LAYAK", "warn": "MERAGUKAN (DEKAT TIDAK LAYAK)", "bad": "TIDAK LAYAK (TAK DIPAKAI)"}
FRYING_LABEL = {"raw": "belum_matang", "ripe": "matang", "burnt": "terlalu_matang"}
MODULE_LABEL = {
    "cassava": lambda r: "layak" if r.level == "ok" else "tidak_layak",
    "dough": lambda r: r.metrics.get("verdict", "baik"),
    "frying": lambda r: FRYING_LABEL.get(r.metrics.get("status"), "belum_matang"),
}
MODULE_TITLE = {
    "cassava": "Singkong",
    "dough": "Adonan",
    "frying": "Penggorengan",
}
NAV = [
    dict(slug="beranda", label="Beranda", icon="grid"),
    dict(slug="cassava", label="Singkong", icon="cassava"),
    dict(slug="frying", label="Penggorengan", icon="frying"),
    dict(slug="dough", label="Adonan", icon="dough"),
    dict(slug="calibration", label="Kalibrasi", icon="calibration"),
    dict(slug="dataset", label="Dataset & Model", icon="database"),
]


def decode_image(data):
    raw = data.getvalue() if hasattr(data, "getvalue") else bytes(data)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def show_quality(quality):
    if not quality:
        return
    with st.expander(f"Kualitas foto: {quality['brightness']} / {quality['sharpness']} / glare {quality['glare']}"):
        cols = st.columns(3)
        cols[0].metric("Kecerahan", quality["brightness"])
        cols[1].metric("Ketajaman", quality["sharpness"])
        cols[2].metric("Silau", quality["glare"])
        for warning in quality.get("warnings", []):
            st.warning(warning)
        if quality.get("ok"):
            st.caption("Kualitas foto memadai untuk analisis.")


def show_items(items):
    if not items:
        st.info("Tidak ada objek yang terukur.")
        return
    rows = []
    for item in items:
        row = {k: v for k, v in item.items() if k not in ("contour", "evidence")}
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def show_explanations(items):
    rows = []
    for index, item in enumerate(items, start=1):
        evidence = item.get("evidence")
        if not evidence:
            continue
        triggers = evidence.get("pemicu") or [dict(faktor="tidak ada ambang terlampaui", nilai="", ambang="", level=item["level"])]
        for trigger in triggers:
            rows.append(dict(
                potong=index, sumber=evidence["sumber"], faktor=trigger["faktor"],
                nilai=trigger["nilai"], ambang=trigger["ambang"], hasil=trigger["level"],
            ))
    if not rows:
        return
    with st.expander("Asal keputusan LAYAK / MERAGUKAN / TIDAK LAYAK per potong"):
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        probabilities = [
            dict(potong=i, **{k: v for k, v in item["evidence"]["probabilitas"].items()})
            for i, item in enumerate(items, start=1) if item.get("evidence", {}).get("probabilitas")
        ]
        if probabilities:
            st.caption("Probabilitas model terlatih (model/cassava.npz)")
            st.dataframe(pd.DataFrame(probabilities), width="stretch", hide_index=True)
        st.caption("Ambang berasal dari data/calibration.json atau nilai awal di amas/config.py.")


def show_result(res, caption="Citra hasil analisis"):
    ui.verdict(res.level, res.verdict, f"{LEVEL_TEXT.get(res.level, res.level)} · Modul {MODULE_TITLE.get(res.module, res.module)} · {caption}")
    left, right = st.columns([3, 2])
    with left:
        st.image(rgb(res.annotated), width="stretch")
    with right:
        pairs = [("Status", LEVEL_TEXT.get(res.level, res.level)), ("Modul", MODULE_TITLE.get(res.module, res.module))]
        detection = res.metrics.get("deteksi")
        if detection:
            pairs.extend([
                ("Mode", detection.get("mode", "kupas")),
                ("Strategi", detection["strategi"]),
                ("Kandidat", detection["kandidat"]),
                ("Terdeteksi", detection["terdeteksi"]),
            ])
        sources = res.metrics.get("sumber_keputusan")
        if sources:
            pairs.append(("Sumber keputusan", ", ".join(f"{k} ({v} potong)" for k, v in sources.items())))
        for key, value in res.metrics.items():
            if key == "quality" or isinstance(value, (dict, list)):
                continue
            pairs.append((key.replace("_", " "), value))
        ui.metric_rows(pairs)
    with st.expander("Detail per objek"):
        show_items(res.items)
    show_explanations(res.items)
    show_quality(res.metrics.get("quality"))


def save_to_dataset(module, bgr, res, key):
    ai_label = MODULE_LABEL[module](res)
    with st.expander("Koreksi pekerja & simpan ke dataset"):
        worker = st.selectbox("Keputusan pekerja", MODULE_CLASSES[module], key=f"worker_{key}")
        note = st.text_input("Catatan pemeriksaan", key=f"note_{key}")
        if st.button("Simpan ke dataset", key=f"save_{key}"):
            path = save_confirmation(module, bgr, ai_label, worker, note)
            st.success(f"Tersimpan: {path.relative_to(ROOT)}")


def pick_image(key, prompt="Pilih gambar"):
    upload_tab, camera_tab = st.tabs(["Unggah foto", "Kamera"])
    with upload_tab:
        uploaded = st.file_uploader(prompt, type=["jpg", "jpeg", "png", "webp", "bmp"], key=f"upload_{key}")
        if uploaded is not None:
            return decode_image(uploaded), uploaded.name
    with camera_tab:
        shot = st.camera_input("Ambil foto dari kamera", key=f"camera_{key}")
        if shot is not None:
            return decode_image(shot), "kamera"
    return None, None


def render_readiness_panel(stats, models):
    rows = []
    for module in MODULE_CLASSES:
        model = models[module]
        count = sum(stats.get(module, {}).values())
        classes = ", ".join(model.classes) if model else "belum ada kelas"
        rows.append(ui.line_row(
            MODULE_TITLE[module],
            f"{count} citra · {classes}",
            ui.badge("Siap" if model else "Belum dilatih", "ok" if model else "warn"),
            min(100, round(count / 80 * 100)),
        ))
    ui.panel("Kesiapan model", "Model terlatih dan jumlah data yang tersedia per modul.", rows)


def render_activity_panel():
    log = read_log()
    if log is None or log.empty:
        ui.panel(
            "Aktivitas terakhir",
            "Koreksi pekerja akan tercatat di sini.",
            ['<div class="mas-empty"><strong>Belum ada aktivitas</strong><span>Simpan hasil pemeriksaan untuk mulai membangun riwayat.</span></div>'],
        )
        return
    rows = []
    for _, entry in log.tail(5).iloc[::-1].iterrows():
        module = MODULE_TITLE.get(entry.get("modul"), entry.get("modul", "-"))
        timestamp = str(entry.get("waktu", ""))[:16].replace("T", " ")
        agree = str(entry.get("sesuai", "")) in ("1", "1.0", "True", "true")
        rows.append(ui.line_row(
            module,
            f"AI: {entry.get('hasil_ai', '-')} · {timestamp}",
            ui.badge(entry.get("keputusan_pekerja", "-"), "ok" if agree else "warn"),
        ))
    ui.panel("Aktivitas terakhir", "Lima koreksi pekerja terbaru.", rows)


def render_home(cfg):
    stats = dataset_stats()
    models = {module: load_model(module) for module in MODULE_CLASSES}
    ready = sum(bool(model) for model in models.values())
    total_images = sum(sum(counts.values()) for counts in stats.values())
    samples = {path.name: path for path in sorted(SAMPLES.glob("*.jpg"))}
    selected = st.query_params.get("sample")
    if selected not in samples:
        selected = next(iter(samples), None)

    ui.hero(
        "SISTEM INSPEKSI GETRUK",
        "Kualitas terjaga dari singkong hingga gorengan sempurna.",
        "Satu dashboard untuk sortasi bahan baku, pemantauan kematangan saat menggoreng, dan pemeriksaan adonan sebelum masuk wajan. Semua keputusan dapat dikoreksi dan dipakai untuk melatih ulang model.",
        [
            f"<b>{len(MODULE_CLASSES)}</b> tahap produksi",
            f"<b>{total_images}</b> citra latih",
            f"<b>{ready}/{len(MODULE_CLASSES)}</b> model siap",
            "Human-in-the-loop",
        ],
    )

    kpis = st.columns(4)
    with kpis[0]:
        ui.kpi("Modul aktif", f"{ready}/{len(MODULE_CLASSES)}", "Singkong · Goreng · Adonan", "teal")
    with kpis[1]:
        ui.kpi("Citra latih", f"{total_images}", "Tersedia untuk pelatihan ulang", "gold")
    with kpis[2]:
        ui.kpi("Kelas terpetakan", f"{sum(len(c) for c in MODULE_CLASSES.values())}", "Label di seluruh modul", "blue")
    with kpis[3]:
        calibrated = CALIB_FILE.exists()
        ui.kpi(
            "Kalibrasi",
            "Aktif" if calibrated else "Default",
            "Ambang tersimpan" if calibrated else "Menggunakan nilai awal",
            "teal" if calibrated else "gold",
        )

    ui.section("ALUR KERJA", "Pilih tahap inspeksi", "Setiap modul menerima foto unggahan atau tangkapan kamera.")
    cards = st.columns(3)
    with cards[0]:
        ui.module_card(
            "cassava", "Sortasi Singkong",
            "Deteksi busuk, serat kasar, cacat warna, dan permukaan basah pada setiap potongan.",
            "Segmentasi + ML", "cassava", "gold",
        )
    with cards[1]:
        ui.module_card(
            "frying", "Penggorengan",
            "Indeks kematangan CIELAB, tren antarframe, dan alarm dua tahap saat gethuk matang.",
            "CIELAB + alarm", "frying", "teal",
        )
    with cards[2]:
        ui.module_card(
            "dough", "Pemeriksaan Adonan",
            "Temukan retakan, lubang, dan indikasi isian bocor sebelum adonan digoreng.",
            "Deteksi cacat", "dough", "blue",
        )

    ui.section("CONTOH CEPAT", "Coba analisis dengan foto contoh", "Klik thumbnail untuk mengganti sampel yang dianalisis.")
    if samples:
        ui.sample_gallery(samples, selected)
        image = cv2.imread(str(samples[selected]))
        if image is not None:
            if selected.startswith("singkong"):
                res = analyze_cassava(image, cfg.cassava)
            elif selected.startswith("goreng"):
                res, _ = analyze_frame(image, cfg.frying)
            else:
                res = analyze_dough(image, cfg.dough)
            ui.section("HASIL ANALISIS", f"Contoh: {selected}", "Dianalisis dengan kalibrasi yang sedang aktif.")
            show_result(res, selected)

    ui.section("STATUS SISTEM", "Ringkasan kesiapan", "Model dan riwayat pemeriksaan terbaru.")
    left, right = st.columns([1.2, 1])
    with left:
        render_readiness_panel(stats, models)
    with right:
        render_activity_panel()
    st.caption("Gunakan menu Kalibrasi untuk mengatur ambang batas dan Dataset & Model untuk melatih ulang.")


def render_cassava(cfg):
    ui.page_head(
        "MODUL 01", "Sortasi Singkong",
        "Deteksi busuk, serat kasar, cacat warna, dan permukaan basah pada setiap potongan.",
        badge="SEGMENTASI + ML", tone="gold",
    )
    kondisi = st.radio(
        "Kondisi singkong",
        ["Sudah dikupas", "Masih berkulit (nilai penampang potongan)"],
        horizontal=True,
        key="cassava_mode",
    )
    mode = "berkulit" if kondisi.startswith("Masih") else "kupas"
    if mode == "berkulit":
        st.caption("Kulit dan alas diabaikan. Potong atau patahkan ujung singkong lalu foto penampangnya; hanya penampang yang dinilai.")
    bgr, name = pick_image("cassava", "Foto potongan singkong")
    if bgr is None:
        ui.empty_state("Belum ada citra", "Unggah foto atau ambil gambar dari kamera untuk memulai.")
        return
    res = analyze_cassava(bgr, cfg.cassava, mode=mode)
    st.session_state["last_cassava"] = (bgr, res)
    show_result(res, name)
    save_to_dataset("cassava", bgr, res, "cassava")


def render_dough(cfg):
    ui.page_head(
        "MODUL 03", "Pemeriksaan Adonan",
        "Deteksi retakan, lubang, dan kebocoran isian sebelum adonan masuk ke wajan.",
        badge="DETEKSI CACAT", tone="ok",
    )
    bgr, name = pick_image("dough", "Foto adonan gethuk")
    if bgr is None:
        ui.empty_state("Belum ada citra", "Unggah foto atau ambil gambar dari kamera untuk memulai.")
        return
    res = analyze_dough(bgr, cfg.dough)
    st.session_state["last_dough"] = (bgr, res)
    show_result(res, name)
    save_to_dataset("dough", bgr, res, "dough")


def render_frying(cfg):
    ui.page_head(
        "MODUL 02", "Pemantauan Penggorengan",
        "Klasifikasi kematangan berbasis warna CIELAB dengan dukungan model ML dan alarm dua tahap.",
        badge="LIVE MONITORING", tone="ok",
    )
    photo_tab, live_tab = st.tabs(["Analisis foto", "Pemantauan kamera"])

    with photo_tab:
        bgr, name = pick_image("frying", "Foto gethuk di wajan")
        if bgr is None:
            ui.empty_state("Belum ada citra", "Unggah foto atau ambil satu gambar dari kamera.")
        else:
            res, _ = analyze_frame(bgr, cfg.frying)
            st.session_state["last_frying"] = (bgr, res)
            show_result(res, name)
            save_to_dataset("frying", bgr, res, "frying_photo")

    with live_tab:
        st.write("Ambil beberapa frame berurutan untuk melihat tren kematangan dan notifikasi otomatis.")
        with st.expander("Area pemantauan (ROI)"):
            c = st.columns(4)
            x1 = c[0].slider("Kiri", 0.0, 0.9, 0.0, 0.05, key="roi_x1")
            y1 = c[1].slider("Atas", 0.0, 0.9, 0.0, 0.05, key="roi_y1")
            x2 = c[2].slider("Kanan", 0.1, 1.0, 1.0, 0.05, key="roi_x2")
            y2 = c[3].slider("Bawah", 0.1, 1.0, 1.0, 0.05, key="roi_y2")
        roi = (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

        if "frying_monitor" not in st.session_state or st.session_state["frying_roi"] != roi:
            st.session_state["frying_monitor"] = FryingMonitor(cfg.frying, roi=roi)
            st.session_state["frying_roi"] = roi
            st.session_state["frying_frame_hash"] = None
            st.session_state.pop("last_frying_live", None)
        monitor = st.session_state["frying_monitor"]

        shot = st.camera_input("Frame baru dari kamera", key="camera_frying_live")
        if shot is not None:
            data = shot.getvalue()
            digest = hashlib.md5(data).hexdigest()
            if st.session_state.get("frying_frame_hash") != digest:
                frame = decode_image(data)
                if frame is not None:
                    res, alert = monitor.update(frame)
                    st.session_state["frying_frame_hash"] = digest
                    st.session_state["last_frying_live"] = (frame, res)
                    if alert:
                        st.session_state["frying_alert_status"] = res.metrics.get("status")
                        st.session_state["frying_alert_played"] = False

        if st.button("Ulangi pemantauan"):
            monitor.reset()
            st.session_state["frying_frame_hash"] = None
            st.session_state["frying_alert_status"] = None
            st.session_state["frying_alert_played"] = False
            st.session_state.pop("last_frying_live", None)
            st.rerun()

        if "last_frying_live" in st.session_state:
            frame, res = st.session_state["last_frying_live"]
            show_result(res, "Frame terakhir")
            save_to_dataset("frying", frame, res, "frying_live")
            if monitor.timeline:
                df = pd.DataFrame(monitor.timeline)
                st.line_chart(df.set_index("t")[["index"]], height=220)
                st.dataframe(df.tail(12), width="stretch", hide_index=True)
            status = st.session_state.get("frying_alert_status")
            if status in ("ripe", "burnt") and not st.session_state.get("frying_alert_played"):
                st.audio(frying_alert_wav(status), format="audio/wav", autoplay=True)
                st.warning("Angkat gethuk sekarang!" if status == "ripe" else "Gethuk sudah gosong, hentikan proses!")
                st.session_state["frying_alert_played"] = True
        else:
            ui.empty_state("Menunggu frame", "Tekan tombol pada kamera untuk menangkap frame pertama.")


def render_calibration(cfg):
    ui.page_head(
        "PENGATURAN", "Kalibrasi & Pengaturan",
        "Ubah ambang batas deteksi. Simpan untuk dipakai semua modul dan sesi berikutnya.",
        badge="AMBANG DETEKSI", tone="warn",
    )
    for section in fields(cfg):
        group = getattr(cfg, section.name)
        with st.expander(MODULE_TITLE.get(section.name, section.name.title()), expanded=section.name == "frying"):
            for item in fields(group):
                value = getattr(group, item.name)
                key = f"cfg_{section.name}_{item.name}"
                if isinstance(value, bool):
                    setattr(group, item.name, st.checkbox(item.name, value, key=key))
                elif isinstance(value, float):
                    step = 0.001 if abs(value) < 1 else (0.01 if abs(value) < 10 else 0.1)
                    setattr(group, item.name, st.number_input(item.name, value=value, step=step, key=key))
                else:
                    setattr(group, item.name, st.number_input(item.name, value=value, step=1, key=key))

    c1, c2, c3 = st.columns(3)
    if c1.button("Simpan kalibrasi", type="primary"):
        save_config(cfg)
        st.success(f"Kalibrasi tersimpan di {CALIB_FILE}")
    if c2.button("Kembalikan ke nilai awal"):
        for section in fields(cfg):
            for item in fields(getattr(cfg, section.name)):
                st.session_state.pop(f"cfg_{section.name}_{item.name}", None)
        st.session_state.cfg = reset_config()
        st.rerun()
    if c3.button("Uji kualitas foto contoh"):
        sample = SAMPLES / "singkong_layak.jpg"
        res = assess_quality(cv2.imread(str(sample)))
        st.json(res)


def render_dataset(cfg):
    ui.page_head(
        "PEMBELAJARAN", "Dataset & Model",
        "Kurasi gambar hasil inspeksi, latih ulang classifier, dan ekspor dataset untuk kebutuhan audit.",
        badge="HUMAN-IN-THE-LOOP", tone="ok",
    )
    stats = dataset_stats()
    models = {module: load_model(module) for module in MODULE_CLASSES}
    kpis = st.columns(3)
    with kpis[0]:
        ui.kpi("Model siap", f"{sum(bool(m) for m in models.values())}/{len(models)}", "Classifier NumPy terlatih", "teal")
    with kpis[1]:
        ui.kpi("Total citra", f"{sum(sum(c.values()) for c in stats.values())}", "Dataset terlabel per kelas", "gold")
    with kpis[2]:
        ui.kpi("Kelas", f"{sum(len(c) for c in MODULE_CLASSES.values())}", "Label aktif di tiga modul", "blue")

    ui.section("STATUS MODEL", "Siap digunakan", "Latih ulang setelah menambah atau mengoreksi dataset.")
    for module in MODULE_CLASSES:
        col1, col2, col3 = st.columns([2, 2, 2])
        model = models[module]
        col1.markdown(f"**{MODULE_TITLE[module]}**")
        col2.markdown(ui.badge("Siap" if model else "Belum dilatih", "ok" if model else "warn"), unsafe_allow_html=True)
        if col3.button(f"Latih ulang {MODULE_TITLE[module]}", key=f"train_{module}"):
            with st.spinner(f"Melatih model {MODULE_TITLE[module]}..."):
                try:
                    report = train_module(module)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success(f"Akurasi latih {report['train_accuracy']:.1%}, validasi {report['val_accuracy']:.1%}")
                    st.json(report)

    ui.section("DISTRIBUSI", "Statistik dataset", "Proporsi citra tiap kelas dari 80 gambar target.")
    rows = []
    for module, class_names in MODULE_CLASSES.items():
        for label in class_names:
            count = stats.get(module, {}).get(label, 0)
            percent = min(100, round(count / 80 * 100))
            rows.append(ui.line_row(f"{MODULE_TITLE[module]} · {label}", f"{count} citra", f"{percent}%", percent))
    ui.panel("Jumlah citra per kelas", "Data contoh dan hasil koreksi pekerja.", rows)

    ui.section("KURASI", "Koreksi dan kelola gambar", "Pindahkan gambar ke kelas lain atau hapus citra yang tidak valid.")
    module = st.selectbox("Modul", list(MODULE_CLASSES), format_func=lambda m: MODULE_TITLE[m])
    items = list_dataset_items(module)
    if not items:
        ui.empty_state("Belum ada gambar", "Tambahkan gambar pada modul ini untuk mulai kurasi.")
    else:
        labels = st.multiselect("Kelas", MODULE_CLASSES[module], default=MODULE_CLASSES[module])
        filtered = [it for it in items if it["label"] in labels]
        st.caption(f"{len(filtered)} gambar dari {len(items)}")
        if not filtered:
            st.info("Pilih minimal satu kelas untuk menampilkan gambar.")
        else:
            cols = st.columns(4)
            for i, item in enumerate(filtered[:12]):
                cols[i % 4].image(rgb(cv2.imread(str(item["path"]))), caption=item["name"], width="stretch")

            chosen = st.selectbox("Gambar yang akan diubah", [f"{it['label']}/{it['name']}" for it in filtered])
            chosen_item = next(it for it in filtered if f"{it['label']}/{it['name']}" == chosen)
            new_label = st.selectbox("Pindahkan ke kelas", MODULE_CLASSES[module], index=MODULE_CLASSES[module].index(chosen_item["label"]))
            c1, c2 = st.columns(2)
            if c1.button("Simpan kelas baru"):
                moved = set_item_label(chosen_item["path"], module, new_label)
                st.success(f"Dipindahkan ke {moved.relative_to(ROOT)}")
            if c2.button("Hapus gambar", type="secondary"):
                delete_item(chosen_item["path"])
                st.rerun()

    with st.expander("Tambah gambar manual"):
        module_add = st.selectbox("Modul", list(MODULE_CLASSES), key="add_module", format_func=lambda m: MODULE_TITLE[m])
        label_add = st.selectbox("Kelas", MODULE_CLASSES[module_add], key="add_label")
        uploaded = st.file_uploader("File gambar", type=["jpg", "jpeg", "png", "webp", "bmp"], key="add_file")
        if uploaded and st.button("Tambah ke dataset"):
            path = add_labeled_image(module_add, label_add, decode_image(uploaded), prefix="manual")
            st.success(f"Ditambahkan: {path.relative_to(ROOT)}")

    log = read_log()
    if log is not None and not log.empty:
        ui.section("AUDIT", "Log pemeriksaan", "Riwayat keputusan AI dan koreksi pekerja.")
        st.dataframe(log.tail(100), width="stretch", hide_index=True)

    archive = export_dataset_zip()
    if archive:
        st.download_button(
            "Unduh arsip dataset (.zip)",
            data=archive,
            file_name=f"amas_dataset_{datetime.now():%Y%m%d}.zip",
            mime="application/zip",
        )


def main():
    st.set_page_config(page_title="AMAS-CV · Dashboard", layout="wide")
    ui.apply_theme()
    if "cfg" not in st.session_state:
        st.session_state.cfg = load_config()
    cfg = st.session_state.cfg

    handlers = {
        "beranda": render_home,
        "cassava": render_cassava,
        "frying": render_frying,
        "dough": render_dough,
        "calibration": render_calibration,
        "dataset": render_dataset,
    }
    slug = st.query_params.get("page", "beranda")
    if slug not in handlers:
        slug = "beranda"
    ready_text = " · ".join(
        f"{MODULE_TITLE[module]}: {'aktif' if load_model(module) else 'kosong'}"
        for module in MODULE_CLASSES
    )
    ui.topbar(__version__, "Sistem siap")
    ui.sidebar(NAV, slug, ready_text)
    handlers[slug](cfg)
    ui.footer(__version__)


if __name__ == "__main__":
    main()
