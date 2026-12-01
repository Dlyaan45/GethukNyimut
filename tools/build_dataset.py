"""Membangun gambar demo (`samples/`), dataset pelatihan terkurasi (`data/dataset/`),
dan melatih model klasifikasi bawaan (`models/*.npz`) untuk ketiga modul AMAS-CV."""
import shutil
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from amas.frying import gethuk_mask
from amas.ml import train_module
from amas.vision import foreground_contours, resize_max

MASTERS = ROOT / "tools" / "masters"
SAMPLES = ROOT / "samples"
DATASET = ROOT / "data" / "dataset"


def _augment_variants(img: np.ndarray, rng: np.random.Generator, n: int) -> list[np.ndarray]:
    variants = [img.copy()]
    for i in range(n - 1):
        v = img.copy()
        if i % 3 == 1:
            v = cv2.flip(v, 1)
        elif i % 3 == 2:
            v = cv2.flip(v, 0)
        if i % 4 == 3:
            v = cv2.rotate(v, cv2.ROTATE_90_CLOCKWISE)

        # Variasi pencahayaan dapur (terang, redup, lampu hangat)
        alpha = float(rng.uniform(0.84, 1.16))
        beta = float(rng.uniform(-14, 14))
        warm_b = float(rng.uniform(0.90, 1.06))
        warm_r = float(rng.uniform(0.94, 1.08))
        arr = v.astype(np.float32) * alpha + beta
        arr[..., 0] *= warm_b
        arr[..., 2] *= warm_r
        v = np.clip(arr, 0, 255).astype(np.uint8)
        variants.append(v)
    return variants


def _extract_piece_crops(img: np.ndarray, min_area: int = 2500) -> list[np.ndarray]:
    im = resize_max(img, 900)
    cnts = foreground_contours(im, min_area=min_area)
    crops = []
    h, w = im.shape[:2]
    for c in cnts[:6]:
        x, y, bw, bh = cv2.boundingRect(c)
        pad = 26
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w, x + bw + pad), min(h, y + bh + pad)
        crop = im[y1:y2, x1:x2]
        if crop.shape[0] >= 80 and crop.shape[1] >= 80:
            crops.append(crop)
    return crops


def _make_golden_frying(raw_bgr: np.ndarray) -> np.ndarray:
    """Transformasi Maillard realistis pada bola gethuk mentah menjadi golden brown."""
    im = resize_max(raw_bgr, 800).copy()
    mask = gethuk_mask(im, min_piece_area=400)
    # Perhalus tepi mask agar transisi ke minyak alami
    soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (9, 9), 0)[..., None]

    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    # Geser kecerahan ke golden brown L*~54, tingkatkan kehangatan a* (+14), b* (+22)
    L_gold = np.clip(L * 0.68 + 2.0, 25.0, 74.0)
    a_gold = np.clip(a + 14.0, -10.0, 32.0)
    b_gold = np.clip(b + 20.0, 10.0, 62.0)

    lab_gold = lab.copy()
    lab_gold[..., 0] = np.clip(L_gold * (255.0 / 100.0), 0, 255)
    lab_gold[..., 1] = np.clip(a_gold + 128.0, 0, 255)
    lab_gold[..., 2] = np.clip(b_gold + 128.0, 0, 255)
    bgr_gold = cv2.cvtColor(lab_gold.astype(np.uint8), cv2.COLOR_LAB2BGR)

    out = im.astype(np.float32) * (1.0 - soft) + bgr_gold.astype(np.float32) * soft
    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_dough_ball_patch(raw_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ambil tekstur bola gethuk bulat asli dari foto penggorengan mentah."""
    im = resize_max(raw_bgr, 800)
    mask = gethuk_mask(im, min_piece_area=800)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(best)
    patch = im[y : y + h, x : x + w].copy()
    pmask = np.zeros((h, w), np.uint8)
    shifted = best - np.array([[[x, y]]], dtype=best.dtype)
    cv2.drawContours(pmask, [shifted], -1, 255, -1)
    pmask = cv2.erode(pmask, np.ones((5, 5), np.uint8))
    return patch, pmask


def _make_dough_sample(slate_bg: np.ndarray, ball_patch: np.ndarray, ball_mask: np.ndarray,
                       kind: str, rng: np.random.Generator) -> np.ndarray:
    canvas = cv2.resize(slate_bg[60:660, 140:740], (560, 560))
    # Tempatkan 1 atau 2 bola adonan di atas nampan batu gelap
    centers = [(280, 280)] if rng.random() < 0.65 else [(175, 275), (385, 285)]
    for cx, cy in centers:
        scale = float(rng.uniform(1.45, 1.75)) if len(centers) == 1 else float(rng.uniform(1.15, 1.35))
        bw = max(80, int(ball_patch.shape[1] * scale))
        bh = max(80, int(ball_patch.shape[0] * scale))
        bp = cv2.resize(ball_patch, (bw, bh), interpolation=cv2.INTER_CUBIC)
        bm = cv2.resize(ball_mask, (bw, bh), interpolation=cv2.INTER_NEAREST)

        # Tambahkan cacat realistis pada permukaan bola adonan
        if kind == "retak":
            p0 = (int(bw * rng.uniform(0.25, 0.35)), int(bh * rng.uniform(0.25, 0.35)))
            pts = [p0]
            for s in range(4):
                nx = int(np.clip(pts[-1][0] + rng.integers(10, 28), 10, bw - 10))
                ny = int(np.clip(pts[-1][1] + rng.integers(10, 28), 10, bh - 10))
                pts.append((nx, ny))
            cv2.polylines(bp, [np.array(pts, np.int32)], False, (36, 46, 62), max(4, bw // 32), cv2.LINE_AA)
            cv2.polylines(bp, [np.array(pts, np.int32)], False, (22, 28, 38), max(2, bw // 60), cv2.LINE_AA)
        elif kind == "berlubang":
            hx = int(bw * rng.uniform(0.40, 0.60))
            hy = int(bh * rng.uniform(0.38, 0.58))
            rad = max(12, int(min(bw, bh) * rng.uniform(0.11, 0.16)))
            cv2.circle(bp, (hx, hy), rad, (28, 38, 56), -1, cv2.LINE_AA)
            cv2.circle(bp, (hx, hy), max(6, rad // 2), (18, 25, 42), -1, cv2.LINE_AA)

        x1 = max(0, cx - bw // 2)
        y1 = max(0, cy - bh // 2)
        x2 = min(canvas.shape[1], x1 + bw)
        y2 = min(canvas.shape[0], y1 + bh)
        cw, ch = x2 - x1, y2 - y1
        if cw <= 0 or ch <= 0:
            continue
        soft = cv2.GaussianBlur((bm[:ch, :cw] > 0).astype(np.float32), (7, 7), 0)[..., None]
        roi = canvas[y1:y2, x1:x2].astype(np.float32)
        canvas[y1:y2, x1:x2] = np.clip(roi * (1.0 - soft) + bp[:ch, :cw].astype(np.float32) * soft, 0, 255).astype(np.uint8)
    return canvas


def main():
    rng = np.random.default_rng(2026)
    if DATASET.exists():
        shutil.rmtree(DATASET)
    if SAMPLES.exists():
        shutil.rmtree(SAMPLES)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    DATASET.mkdir(parents=True, exist_ok=True)

    c_ok1 = cv2.imread(str(MASTERS / "cassava_ok_1.jpg"))
    c_ok2 = cv2.imread(str(MASTERS / "cassava_ok_2.jpg"))
    c_busuk = cv2.imread(str(MASTERS / "cassava_busuk.jpg"))
    c_serat = cv2.imread(str(MASTERS / "cassava_serat.jpg"))
    f_raw = cv2.imread(str(MASTERS / "frying_raw.jpg"))
    f_burnt = cv2.imread(str(MASTERS / "frying_burnt.jpg"))
    f_golden = _make_golden_frying(f_raw)

    # 1. Simpan gambar contoh demo realistis di samples/
    cv2.imwrite(str(SAMPLES / "singkong_layak.jpg"), resize_max(c_ok1, 900))
    cv2.imwrite(str(SAMPLES / "singkong_mentega.jpg"), resize_max(c_ok2, 900))
    cv2.imwrite(str(SAMPLES / "singkong_busuk.jpg"), resize_max(c_busuk, 900))
    cv2.imwrite(str(SAMPLES / "singkong_serat.jpg"), resize_max(c_serat, 900))
    cv2.imwrite(str(SAMPLES / "goreng_belum_matang.jpg"), resize_max(f_raw, 800))
    cv2.imwrite(str(SAMPLES / "goreng_golden.jpg"), f_golden)
    cv2.imwrite(str(SAMPLES / "goreng_gosong.jpg"), resize_max(f_burnt, 800))

    ball_patch, ball_mask = _extract_dough_ball_patch(f_raw)
    slate_bg = resize_max(c_ok2, 900)
    cv2.imwrite(str(SAMPLES / "adonan_baik.jpg"), _make_dough_sample(slate_bg, ball_patch, ball_mask, "baik", rng))
    cv2.imwrite(str(SAMPLES / "adonan_retak.jpg"), _make_dough_sample(slate_bg, ball_patch, ball_mask, "retak", rng))
    cv2.imwrite(str(SAMPLES / "adonan_berlubang.jpg"), _make_dough_sample(slate_bg, ball_patch, ball_mask, "berlubang", rng))

    # 2. Bangun dataset terkurasi di data/dataset/<modul>/<kelas>/
    def save_batch(module: str, label: str, images: list[np.ndarray], prefix: str):
        d = DATASET / module / label
        d.mkdir(parents=True, exist_ok=True)
        for idx, im in enumerate(images, start=1):
            cv2.imwrite(str(d / f"{prefix}_{idx:03d}.jpg"), im)

    # Modul 1: Singkong (potongan penuh + crop per potong teraugmentasi)
    ok_sources = [resize_max(c_ok1, 900), resize_max(c_ok2, 900)]
    ok_sources += _extract_piece_crops(c_ok1) + _extract_piece_crops(c_ok2)
    ok_aug = []
    for s in ok_sources:
        ok_aug.extend(_augment_variants(s, rng, 5))
    save_batch("cassava", "layak", ok_aug, "layak")

    bad_sources = [resize_max(c_busuk, 900), resize_max(c_serat, 900)]
    bad_sources += _extract_piece_crops(c_busuk) + _extract_piece_crops(c_serat)
    bad_aug = []
    for s in bad_sources:
        bad_aug.extend(_augment_variants(s, rng, 4))
    save_batch("cassava", "tidak_layak", bad_aug, "tidak_layak")

    # Modul 2: Penggorengan
    save_batch("frying", "belum_matang", _augment_variants(resize_max(f_raw, 800), rng, 24), "raw")
    save_batch("frying", "matang", _augment_variants(f_golden, rng, 24), "golden")
    save_batch("frying", "terlalu_matang", _augment_variants(resize_max(f_burnt, 800), rng, 24), "burnt")

    # Modul 3: Adonan
    for kind in ("baik", "retak", "berlubang"):
        imgs = []
        for _ in range(8):
            base = _make_dough_sample(slate_bg, ball_patch, ball_mask, kind, rng)
            imgs.extend(_augment_variants(base, rng, 3))
        save_batch("dough", kind, imgs, kind)

    print("Dataset dan contoh selesai dibuat:")
    for mod in ("cassava", "dough", "frying"):
        rep = train_module(mod)
        print(f"  [{mod}] total={rep['total_samples']} kelas={rep['per_class']} "
              f"train_acc={rep['train_accuracy']:.1%} val_acc={rep['val_accuracy']:.1%}")


if __name__ == "__main__":
    main()
