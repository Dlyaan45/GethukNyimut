"""Modul 1 - Smart Cassava Sorting.
Menggabungkan segmentasi objek OpenCV, analisis cacat visual (busuk, serat kasar,
cacat warna, kilap), dan model terlatih (`models/cassava.npz`) dari dataset."""
import cv2
import numpy as np
from .config import CassavaCfg
from .ml import extract_features, load_model
from .vision import (
    AMBER, DETECTION_DEBUG, GREEN, RED, Result,
    assess_quality, foreground_contours, normalize_lighting,
    overlay_mask, put_label, resize_max,
)

LABEL = {"ok": "LAYAK", "warn": "MERAGUKAN (DEKAT TIDAK LAYAK)", "bad": "TIDAK LAYAK (TAK DIPAKAI)"}
COLOR = {"ok": GREEN, "warn": AMBER, "bad": RED}


def _analyze_piece(bgr, mask, cfg: CassavaCfg, clf=None):
    smooth_bgr = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    area = int(mask.sum() // 255)
    inner = cv2.erode(mask, np.ones((9, 9), np.uint8))
    m = (inner > 0) if np.any(inner > 0) else (mask > 0)
    inner_px = max(int(m.sum()), 1)

    s_m, v_m = hsv[..., 1][m], hsv[..., 2][m]
    L_m, a_m, b_m = L[m], a[m], b[m]

    L_ref = float(np.median(L_m))
    a_ref = float(np.median(a_m))
    b_ref = float(np.median(b_m))
    if len(L_m) > 10 and float(np.std(L_m)) > 1.0:
        slope_a = float(np.polyfit(L_m, a_m, 1)[0])
        slope_b = float(np.polyfit(L_m, b_m, 1)[0])
    else:
        slope_a, slope_b = 0.0, 0.0

    sigma = max(12, min(L.shape[:2]) // 15)
    local_L = cv2.GaussianBlur(L, (0, 0), sigma)
    rot_full = ((hsv[..., 2] < cfg.rot_v_max) | (L < cfg.rot_l_max)
                | (((local_L - L) > cfg.rot_delta_l * 0.65) & (L < 60.0)))
    rot = float(rot_full[m].mean())

    chroma_full = np.sqrt(
        (a - (a_ref + slope_a * (L - L_ref))) ** 2
        + (b - (b_ref + slope_b * (L - L_ref))) ** 2
    )
    unnatural_full = (((a < -16.0) | (b < -6.0) | (a > 11.0))
                      & (chroma_full > 10.0) & (L < 78.0))
    discolor_full = (~rot_full) & ((chroma_full > cfg.discolor_delta_ab) | unnatural_full)
    discolor = float(discolor_full[m].mean())
    shine = float(((v_m > 242) & (s_m < 20)).mean())

    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(smooth, 70, 165)
    fiber = float((edges[m] > 0).sum() / inner_px)

    rot_mask = np.zeros(mask.shape, np.uint8)
    discolor_mask = np.zeros(mask.shape, np.uint8)
    rot_mask[m & rot_full] = 255
    discolor_mask[m & discolor_full] = 255

    reasons, level, triggers = [], "ok", []

    def bump(lv, factor=None, value=None, limit=None):
        nonlocal level
        if factor is not None:
            triggers.append(dict(faktor=factor, nilai=round(float(value), 3), ambang=round(float(limit), 3), level=lv))
        if {"ok": 0, "warn": 1, "bad": 2}[lv] > {"ok": 0, "warn": 1, "bad": 2}[level]:
            level = lv

    if rot >= cfg.rot_ratio_bad:
        bump("bad", "busuk (Lab/HSV gelap)", rot, cfg.rot_ratio_bad)
        reasons.append(f"indikasi busuk ({rot:.1%} ≥ {cfg.rot_ratio_bad:.1%})")
    elif rot >= cfg.rot_ratio_warn:
        bump("warn", "bercak gelap", rot, cfg.rot_ratio_warn)
        reasons.append(f"bercak gelap ({rot:.1%} ≥ {cfg.rot_ratio_warn:.1%})")
    if fiber >= cfg.fiber_bad:
        bump("bad", "serat kasar (Canny)", fiber, cfg.fiber_bad)
        reasons.append(f"serat kasar ({fiber:.1%} ≥ {cfg.fiber_bad:.1%})")
    elif fiber >= cfg.fiber_warn:
        bump("warn", "serat mencurigakan", fiber, cfg.fiber_warn)
        reasons.append(f"serat mencurigakan ({fiber:.1%} ≥ {cfg.fiber_warn:.1%})")
    if discolor >= cfg.discolor_bad:
        bump("bad", "cacat warna (ΔLab)", discolor, cfg.discolor_bad)
        reasons.append(f"cacat warna ({discolor:.1%} ≥ {cfg.discolor_bad:.1%})")
    elif discolor >= cfg.discolor_warn:
        bump("warn", "warna tak merata", discolor, cfg.discolor_warn)
        reasons.append(f"warna tak merata ({discolor:.1%} ≥ {cfg.discolor_warn:.1%})")
    if shine >= cfg.shine_warn:
        bump("warn", "permukaan berkilap", shine, cfg.shine_warn)
        reasons.append(f"permukaan basah/berkilap ({shine:.1%} ≥ {cfg.shine_warn:.1%})")

    ml_pred, ml_conf, probs = None, None, {}
    ml_role = "model tidak tersedia"
    if clf is not None:
        ml_role = "model tidak mengubah keputusan"
        level_before_ml = level
        feat = extract_features(bgr, mask)
        ml_pred, ml_conf, probs = clf.predict(feat)
        p_bad = probs.get("tidak_layak", 0.0) + probs.get("busuk", 0.0) + probs.get("serat_kasar", 0.0)
        p_ok = probs.get("layak", 0.0)
        cv_clean = rot < 0.01 and fiber < 0.01 and discolor < 0.02 and shine < 0.05
        cv_no_defect = (rot < 0.02 and fiber < 0.01 and shine < 0.05
                        and (discolor < 0.02 or (discolor < 0.16 and b_ref > a_ref + 4.0)))
        if p_bad >= 0.62:
            if cv_clean or cv_no_defect:
                ml_role = "menandai meragukan (ML tanpa bukti visual)"
                bump("warn", "model ML tanpa bukti visual", p_bad, 0.62)
                if level_before_ml == "ok":
                    reasons.append("model menduga cacat tanpa bukti visual; anggap mendekati TIDAK LAYAK")
            else:
                ml_role = "menguatkan tidak layak" if level_before_ml == "bad" else "menetapkan tidak layak"
                bump("bad", "model ML probabilitas tidak layak", p_bad, 0.62)
                if level_before_ml != "bad":
                    reasons.append(f"model ML ({p_bad:.0%} tidak layak; tidak bisa digunakan)")
        elif (p_ok >= 0.80 and rot < cfg.rot_ratio_warn
              and fiber < cfg.fiber_warn and discolor < cfg.discolor_warn):
            ml_role = "menguatkan layak"
            level = "ok"
            reasons = []
            triggers = [dict(faktor="model ML probabilitas layak", nilai=round(p_ok, 3), ambang=0.80, level="ok")]
        elif 0.40 <= p_bad < 0.62 and level == "ok":
            ml_role = "menandai meragukan"
            bump("warn", "model ML ragu (dekat tidak layak)", p_bad, 0.40)
            reasons.append("ragu; perlakukan sebagai calon TIDAK LAYAK")

    if ml_role.startswith("menetapkan"):
        source = "model ML"
    elif ml_role == "menguatkan layak":
        source = "model ML + aturan CV"
    elif ml_role == "menguatkan tidak layak":
        source = "aturan CV + model ML"
    elif ml_role.startswith("menandai meragukan"):
        source = "model ML (mendekati tidak layak)"
    elif triggers:
        source = "aturan CV"
    elif clf is not None:
        source = "aturan CV (model mendukung)"
    else:
        source = "aturan CV"

    penalty = rot * 260.0 + fiber * 320.0 + discolor * 120.0 + shine * 50.0
    cv_score = max(0.0, min(100.0, 100.0 - penalty))
    if ml_conf is not None and ml_pred is not None:
        ml_score = 100.0 * (1.0 - (probs.get("tidak_layak", 0.0) + probs.get("busuk", 0.0) + probs.get("serat_kasar", 0.0)))
        score = int(round(0.55 * ml_score + 0.45 * cv_score))
    else:
        score = int(round(cv_score))

    return (
        dict(
            level=level, reasons=reasons, area=area, score=score,
            rot=round(rot, 3), fiber=round(fiber, 3),
            discolor=round(discolor, 3), shine=round(shine, 3),
            ml_pred=ml_pred, ml_conf=round(ml_conf, 3) if ml_conf is not None else None,
            evidence=dict(
                sumber=source, peran_model=ml_role,
                probabilitas={k: round(float(v), 3) for k, v in probs.items()},
                pemicu=triggers,
                ambang=dict(
                    rot_warn=cfg.rot_ratio_warn, rot_bad=cfg.rot_ratio_bad,
                    fiber_warn=cfg.fiber_warn, fiber_bad=cfg.fiber_bad,
                    warna_warn=cfg.discolor_warn, warna_bad=cfg.discolor_bad,
                    kilap_warn=cfg.shine_warn,
                ),
            ),
        ),
        rot_mask,
        discolor_mask,
    )


def _cut_surface_mask(bgr, mask):
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    inner = cv2.erode(mask, np.ones((5, 5), np.uint8))
    if not np.any(inner):
        inner = mask
    ring = cv2.dilate(mask, np.ones((7, 7), np.uint8)) - cv2.erode(mask, np.ones((7, 7), np.uint8))
    skin = (ring > 0) & (L < 58.0) & ((b - a) < 4.0)
    face = (inner > 0) & ~skin
    if face.sum() < 0.05 * max(int(inner.sum()), 1):
        face = inner > 0
    out = np.zeros_like(mask)
    out[face] = 255
    return out


def _refine_piece_mask(bgr, mask):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    rb = bgr[..., 2].astype(np.int16) - bgr[..., 0].astype(np.int16)
    seed = (L > 62.0) & ((rb > 8) | ((b - a) > 4.0)) & (hsv[..., 2] > 105)

    pm = mask > 0
    x, y, w, h = cv2.boundingRect(mask)
    pad = max(6, int(0.12 * max(w, h)))
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)
    box = np.zeros_like(pm)
    box[y1:y2, x1:x2] = True

    local = np.count_nonzero(seed & pm)
    expanded = np.count_nonzero(seed & box)
    source = (seed & pm) if local >= max(400, 0.05 * np.count_nonzero(pm)) else (seed & box)
    if np.count_nonzero(source) < 400:
        return mask, True

    raw = cv2.morphologyEx(source.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    threshold = max(400.0, 0.06 * float(np.count_nonzero(source)))
    kept = 0
    for c in cnts:
        if cv2.contourArea(c) >= threshold:
            comp = np.zeros_like(mask)
            cv2.drawContours(comp, [c], -1, 255, -1)
            out[(comp > 0) & (raw > 0)] = 255
            kept += 1
    if not kept:
        return mask, True

    holes, hierarchy = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        filled = float(cv2.countNonZero(out))
        for i, c in enumerate(holes):
            area = cv2.contourArea(c)
            if hierarchy[0][i][3] >= 0 and 25.0 < area <= 0.12 * filled:
                cv2.drawContours(out, [c], -1, 255, -1)
    return out, False


def analyze(bgr, cfg: CassavaCfg = None, mode: str = "kupas") -> Result:
    cfg = cfg or CassavaCfg()
    bgr = resize_max(bgr)
    quality = assess_quality(bgr)
    proc = normalize_lighting(bgr)
    out = bgr.copy()

    clf = load_model("cassava") if cfg.use_ml else None
    engine = "Hybrid ML + OpenCV" if clf is not None else "OpenCV Adaptif"

    cnts = foreground_contours(proc, min_area=cfg.min_piece_area)
    img_area = proc.shape[0] * proc.shape[1]
    pieces, skipped = [], 0
    for c in cnts:
        pm = np.zeros(proc.shape[:2], np.uint8)
        cv2.drawContours(pm, [c], -1, 255, -1)
        mb, _, mr = [float(v) for v in cv2.mean(proc, pm)[:3]]
        if mr - mb < 8.0 and cv2.contourArea(c) < 0.02 * img_area:
            skipped += 1
            continue
        pieces.append((c, pm))
    detection = dict(
        strategi=DETECTION_DEBUG.get("strategi", "-"),
        kandidat=DETECTION_DEBUG.get("contours", 0),
        terdeteksi=len(pieces),
        diabaikan_netral=skipped,
        mode=mode,
    )
    items = []
    weak = 0
    for idx_c, (c, pm) in enumerate(pieces, start=1):
        if mode == "berkulit":
            pm = _cut_surface_mask(proc, pm)
        pm, unclear = _refine_piece_mask(proc, pm)
        weak += int(unclear)
        if unclear:
            r = dict(
                level="warn", score=0.5, area=int(cv2.countNonZero(pm)), rot=0.0, fiber=0.0,
                discolor=0.0, shine=0.0, rot_ratio=0.0, amber_ratio=0.0, fiber_ratio=0.0,
                reasons=["Penampang kurang jelas (terlalu gelap); anggap mendekati TIDAK LAYAK sampai foto ulang"],
                evidence=dict(sumber="gambar kurang jelas", peran_model="tidak dipakai",
                              probabilitas={}, pemicu=[], ambang={}),
            )
            rot_m, disc_m = np.zeros(proc.shape[:2], np.uint8), np.zeros(proc.shape[:2], np.uint8)
        else:
            r, rot_m, disc_m = _analyze_piece(proc, pm, cfg, clf=clf)
        r["box"] = cv2.boundingRect(c)
        items.append(r)

        overlay_mask(out, disc_m, AMBER, alpha=0.30)
        overlay_mask(out, rot_m, RED, alpha=0.45)
        x, y, w, h = r["box"]
        cv2.drawContours(out, [c], -1, COLOR[r["level"]], 3)
        reason_txt = ": " + ", ".join(r["reasons"]) if r["reasons"] else ""
        txt = f"#{idx_c} {LABEL[r['level']]} ({r['score']}){reason_txt}"
        put_label(out, txt, (x, y), COLOR[r["level"]], 0.48)

    detection["kurang_jelas"] = weak
    n = len(items)
    bad = sum(i["level"] == "bad" for i in items)
    warn = sum(i["level"] == "warn" for i in items)
    ok = n - bad - warn
    avg_score = round(sum(i["score"] for i in items) / n, 1) if n else 0.0

    if n == 0:
        verdict, level = (
            "Tidak ada singkong terdeteksi; anggap mendekati TIDAK LAYAK. Perbaiki cahaya/latar, atau turunkan "
            "min_piece_area di Kalibrasi jika potongannya kecil.", "warn"
        )
    elif bad:
        verdict, level = f"{bad} potong TIDAK LAYAK dari {n}. Sudah tidak bisa digunakan; pisahkan/buang sebelum dikukus.", "bad"
    elif warn:
        verdict, level = f"{warn} potong MERAGUKAN, mendekati TIDAK LAYAK dari {n}. Jangan dipakai sebelum diverifikasi.", "warn"
    else:
        verdict, level = f"Semua {n} potong singkong LAYAK diolah.", "ok"

    sources = {}
    for item in items:
        key = item["evidence"]["sumber"]
        sources[key] = sources.get(key, 0) + 1

    return Result(
        "cassava", verdict, level, out, items,
        dict(total=n, layak=ok, manual=warn, tidak_layak=bad,
             avg_score=avg_score, engine=engine, quality=quality, deteksi=detection,
             sumber_keputusan=sources,
              dasar="Per potong: MERAGUKAN = mendekati TIDAK LAYAK (jangan dipakai sebelum diverifikasi); "
                    "TIDAK LAYAK = sudah tidak bisa digunakan/dibuang; agregat: ada yang TIDAK LAYAK => TIDAK LAYAK, "
                    "jika ada yang MERAGUKAN => jangan dinyatakan LAYAK."),
    )
