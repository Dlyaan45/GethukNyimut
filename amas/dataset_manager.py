"""Manajemen dataset terlabel, kurasi Baik/Salah, log pemeriksaan human-in-the-loop,
dan ekspor arsip dataset."""
import csv
import io
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MODULE_CLASSES = {
    "cassava": ["layak", "tidak_layak"],
    "dough": ["baik", "retak", "berlubang"],
    "frying": ["belum_matang", "matang", "terlalu_matang"],
}


def save_confirmation(module: str, image_bgr, ai_label: str, worker_label: str, note: str = "", data_dir: Path = None) -> Path:
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    log_file = base / "log_pemeriksaan.csv"
    ts = datetime.now()
    folder = base / "dataset" / module / worker_label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{ts:%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(path), image_bgr)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    new = not log_file.exists()
    rel_path = f"{module}/{worker_label}/{path.name}"
    with open(log_file, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["waktu", "modul", "hasil_ai", "keputusan_pekerja", "sesuai", "catatan", "file"])
        w.writerow([ts.isoformat(timespec="seconds"), module, ai_label, worker_label, int(ai_label == worker_label), note, rel_path])
    return path


def read_log(data_dir: Path = None):
    import pandas as pd
    log_file = (Path(data_dir) if data_dir is not None else DATA_DIR) / "log_pemeriksaan.csv"
    return pd.read_csv(log_file) if log_file.exists() else None


def add_labeled_image(module: str, label: str, image_bgr, prefix: str = "img", data_dir: Path = None) -> Path:
    base = (Path(data_dir) if data_dir is not None else DATA_DIR) / "dataset" / module / label
    base.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    out = base / f"{prefix}_{ts:%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(out), image_bgr)
    return out


def list_dataset_items(module: str, label: str = None, data_dir: Path = None) -> list[dict]:
    ds_root = (Path(data_dir) if data_dir is not None else DATA_DIR) / "dataset" / module
    if not ds_root.exists():
        return []
    dirs = [ds_root / label] if label else sorted([d for d in ds_root.iterdir() if d.is_dir()])
    items = []
    for d in dirs:
        if not d.exists():
            continue
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                items.append(dict(module=module, label=d.name, name=f.name, path=f))
    return items


def set_item_label(item_path: Path, module: str, new_label: str, data_dir: Path = None) -> Path:
    """Pindahkan foto dataset ke kelas baru (misalnya mengoreksi Baik <-> Tidak Layak)."""
    src = Path(item_path)
    if not src.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {src}")
    dst_dir = (Path(data_dir) if data_dir is not None else DATA_DIR) / "dataset" / module / new_label
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.resolve() == src.resolve():
        return src
    if dst.exists():
        dst = dst_dir / f"{src.stem}_{datetime.now():%H%M%S_%f}{src.suffix}"
    shutil.move(str(src), str(dst))
    return dst


def delete_item(item_path: Path) -> None:
    p = Path(item_path)
    if p.exists() and p.is_file():
        p.unlink()


def dataset_stats(data_dir: Path = None) -> dict:
    ds_root = (Path(data_dir) if data_dir is not None else DATA_DIR) / "dataset"
    stats = {}
    if not ds_root.exists():
        return stats
    for mod_dir in sorted(p for p in ds_root.iterdir() if p.is_dir()):
        cls_counts = {}
        for cls_dir in sorted(p for p in mod_dir.iterdir() if p.is_dir()):
            count = sum(1 for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
            if count > 0:
                cls_counts[cls_dir.name] = count
        if cls_counts:
            stats[mod_dir.name] = cls_counts
    return stats


def export_dataset_zip(data_dir: Path = None) -> bytes | None:
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    ds_root = base / "dataset"
    if not ds_root.exists():
        return None
    files = [p for p in ds_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not files:
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, arcname=p.relative_to(ds_root))
        log_file = base / "log_pemeriksaan.csv"
        if log_file.exists():
            zf.write(log_file, arcname="log_pemeriksaan.csv")
    return buf.getvalue()
