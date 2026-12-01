"""Utilitas visi komputer bersama: pemeriksaan kualitas foto, normalisasi cahaya,
segmentasi objek (singkong, adonan, gethuk di wajan), dan visualisasi anotasi."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from .config import QualityCfg

GREEN = (80, 175, 76)
RED = (54, 67, 244)
AMBER = (7, 193, 255)
BLUE = (243, 150, 33)
DETECTION_DEBUG = {}
DETECTION_STRATEGIES = (
    "otsu_terang", "jarak_warna_tepi", "otsu_gelap",
    "kuning_singkong", "jarak_warna_longgar", "kontras_lokal",
)


@dataclass
class Result:
    """Hasil standar semua modul."""
    module: str
    verdict: str
    level: str                   # "ok" | "warn" | "bad"
    annotated: np.ndarray
    items: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def resize_max(bgr, max_side: int = 960):
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1.0:
        bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return bgr


def assess_quality(bgr, cfg: QualityCfg = None) -> dict:
    cfg = cfg or QualityCfg()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    glare = float(((hsv[..., 2] > 246) & (hsv[..., 1] < 24)).mean())

    warnings = []
    if brightness < cfg.min_brightness:
        warnings.append("Pencahayaan terlalu gelap; tambah lampu agar warna akurat.")
    elif brightness > cfg.max_brightness:
        warnings.append("Gambar terlalu terang/overexposed; kurangi sorotan langsung.")
    if sharpness < cfg.min_sharpness:
        warnings.append("Gambar buram/goyang; stabilkan kamera saat memotret.")
    if glare > cfg.max_glare_ratio:
        warnings.append("Terlalu banyak pantulan silau; ubah sudut kamera atau lampu.")

    return dict(
        ok=len(warnings) == 0,
        warnings=warnings,
        brightness=round(brightness, 1),
        sharpness=round(sharpness, 1),
        glare=round(glare, 3),
    )


def normalize_lighting(bgr):
    """Koreksi white-balance berbasis area terang rendah-saturasi agar stabil di lampu
    dapur tanpa terpengaruh warna meja/nampan dan tanpa channel clipping."""
    arr = bgr.astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lum = arr.mean(axis=2)
    valid = (arr.max(axis=2) < 245) & (lum > 40) & (hsv[..., 1] < 115)
    if not np.any(valid):
        return bgr
    vals = arr[valid]
    lum_v = lum[valid]
    thr = float(np.percentile(lum_v, 90))
    bright = vals[lum_v >= thr]
    means = (bright.mean(axis=0) if len(bright) >= 50 else vals.mean(axis=0)) + 1e-5
    target = float(np.mean(means))
    gains = np.clip(target / means, 0.85, 1.15)
    p99 = float(np.percentile((vals * gains).max(axis=1), 99))
    if p99 > 250.0:
        gains = gains * (250.0 / p99)
    return np.clip(arr * gains, 0, 255).astype(np.uint8)


def _filter_contours(cnts, shape_hw, min_area: int, relaxed: bool = False, lab=None):
    h, w = shape_hw
    img_area = h * w
    kept = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        touches_border = (x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2)
        if relaxed:
            if area > 0.94 * img_area:
                continue
            if aspect > 12.0:
                continue
        else:
            if touches_border and (aspect > 5.0 or area > 0.72 * img_area):
                continue
            if touches_border and area < 0.02 * img_area:
                solidity = area / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
                yellowness = None
                if lab is not None:
                    x1, y1 = max(0, x), max(0, y)
                    x2, y2 = min(w, x + bw), min(h, y + bh)
                    patch = np.zeros((y2 - y1, x2 - x1), np.uint8)
                    shifted = c - np.array([[[x1, y1]]], dtype=c.dtype)
                    cv2.drawContours(patch, [shifted], -1, 255, -1)
                    sample = lab[y1:y2, x1:x2][patch > 0]
                    if len(sample):
                        med = np.median(sample, axis=0)
                        yellowness = med[2] - med[1]
                if yellowness is not None:
                    if yellowness < 6.0:
                        continue
                elif solidity < 0.8:
                    continue
            if area > 0.90 * img_area:
                continue
        kept.append(c)
    return kept


def _morph_mask(mask, shape_hw, scale: float = 1.0):
    k_open = 7 if scale >= 1.0 else (5 if scale > 0 else 3)
    k_close = 15 if scale >= 1.0 else (9 if scale > 0 else 5)
    e_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
    e_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, e_open)
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, e_close, iterations=2)


def _filter_fragments(cnts, shape_hw, min_area: int):
    if len(cnts) < 2:
        return cnts
    h, w = shape_hw
    cutoff = max(min_area, 0.005 * h * w)
    info = []
    for c in cnts:
        area = cv2.contourArea(c)
        moments = cv2.moments(c)
        if moments["m00"]:
            center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        else:
            x, y, bw, bh = cv2.boundingRect(c)
            center = (x + bw / 2.0, y + bh / 2.0)
        info.append((c, area, center))
    large = [entry for entry in info if entry[1] >= cutoff]
    kept = list(large)
    for entry in info:
        if entry[1] >= cutoff:
            continue
        attached = False
        for other in large:
            dx = entry[2][0] - other[2][0]
            dy = entry[2][1] - other[2][1]
            if dx * dx + dy * dy < (1.5 * np.sqrt(other[1])) ** 2:
                attached = True
                break
        if not attached:
            kept.append(entry)
    return [entry[0] for entry in kept] or cnts


def _contour_score(cnts, lab, border_med, shape_hw):
    h, w = shape_hw
    img_area = float(h * w)
    areas = [cv2.contourArea(c) for c in cnts[:16]]
    frac = sum(areas) / img_area
    max_rel = max(areas) / img_area if areas else 0.0
    score = 0.0
    if 0.04 <= frac <= 0.75:
        score += 4.0
    elif 0.01 <= frac < 0.04 or 0.75 < frac <= 0.90:
        score += 1.0
    else:
        score -= 4.0
    score += 2.0 if max_rel > 0.05 else (0.5 if max_rel > 0.015 else -1.5)

    boxes = [cv2.boundingRect(c) for c in cnts[:16]]
    x0 = max(0, min(b[0] for b in boxes))
    y0 = max(0, min(b[1] for b in boxes))
    x1 = min(w, max(b[0] + b[2] for b in boxes))
    y1 = min(h, max(b[1] + b[3] for b in boxes))
    if x1 > x0 and y1 > y0:
        union = np.zeros((y1 - y0, x1 - x0), np.uint8)
        shifted = [c - np.array([[[x0, y0]]], dtype=c.dtype) for c in cnts[:16]]
        cv2.drawContours(union, shifted, -1, 255, -1)
        pixels = lab[y0:y1, x0:x1][union > 0]
        if len(pixels):
            med = np.median(pixels, axis=0)
            sep = float(np.linalg.norm(med - border_med)) / 25.0
            score += min(sep, 1.5)
            if med[0] < 75.0:
                score -= 6.0
            elif med[0] < 115.0:
                score -= 2.0
            warmth = float(med[2] - med[1])
            score += 1.5 if warmth > 4.0 else (-1.0 if warmth < -2.0 else 0.0)

    for c in cnts[:8]:
        area = cv2.contourArea(c)
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        score += 0.2 if aspect <= 4.5 else -0.2
        if area / img_area < 0.008:
            score -= 1.5
    for c in cnts[:3]:
        solidity = cv2.contourArea(c) / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
        score += 0.3 if solidity > 0.72 else -0.3
    score -= max(0, len(cnts) - 2) * 1.5
    return score


def foreground_contours(bgr, min_area: int = 1200, thr: float = 20.0):
    """Segmentasi objek dengan beberapa strategi pendekatan (Otsu terang/gelap,
    jarak warna tepi, kuning singkong, dan kontras lokal) lalu memilih yang paling
    menyerupai objek, termasuk saat latar serupa warnanya atau potongannya kecil."""
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_u8 = lab[..., 0].astype(np.uint8)
    h, w = lab.shape[:2]
    min_area = min(min_area, max(400, int(h * w * 0.002)))

    band = max(4, min(h, w) // 25)
    border = np.concatenate([
        lab[:band].reshape(-1, 3), lab[-band:].reshape(-1, 3),
        lab[:, :band].reshape(-1, 3), lab[:, -band:].reshape(-1, 3),
    ])
    border_med = np.median(border, axis=0)
    center = lab[h // 8 : 7 * h // 8, w // 8 : 7 * w // 8]
    center_L = center[..., 0].astype(np.uint8)

    dl = lab[..., 0] - border_med[0]
    da = lab[..., 1] - border_med[1]
    db = lab[..., 2] - border_med[2]
    chroma = np.sqrt(da * da + db * db)
    dist = np.sqrt((0.75 * dl) ** 2 + (1.35 * da) ** 2 + (1.35 * db) ** 2)

    candidates = []
    if np.median(center_L) < 125:
        otsu, _ = cv2.threshold(center_L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        otsu = max(95, min(175, int(otsu)))
        candidates.append(L_u8 >= otsu)
    candidates.append((dist > thr) & ~((dl < 0) & (dl > -28.0) & (chroma < 8.0)))
    otsu_all, _ = cv2.threshold(center_L, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if 40 < otsu_all < 225:
        candidates.append(L_u8 <= int(otsu_all))
    candidates.append((db > max(5.0, border_med[2] - 128.0 + 7.0)) & (lab[..., 0] > border_med[0] - 30.0))
    candidates.append(dist > max(8.0, thr * 0.6))
    local_ref = cv2.GaussianBlur(lab[..., 0], (0, 0), max(12, min(h, w) // 12))
    candidates.append(np.abs(lab[..., 0] - local_ref) > 14.0)

    best, best_score = [], -1e9
    relaxed_best, relaxed_score = [], -1e9
    DETECTION_DEBUG.clear()
    for index, candidate in enumerate(candidates):
        raw = candidate.astype(np.uint8) * 255
        if not np.any(raw):
            continue
        for scale in (1.0, 0.5):
            mask = _morph_mask(raw, (h, w), scale)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bonus = 1.5 - 0.25 * index - (0.5 if scale == 0.5 else 0.0)
            kept = _filter_contours(cnts, (h, w), min_area, lab=lab)
            if kept:
                score = _contour_score(kept, lab, border_med, (h, w)) + bonus
                if score > best_score:
                    best, best_score = kept, score
                    DETECTION_DEBUG.update(strategy=index, strategi=DETECTION_STRATEGIES[index],
                                           scale=scale, score=round(score, 2), contours=len(kept))
            if not kept:
                light = _filter_contours(cnts, (h, w), max(80, min_area // 3), relaxed=True, lab=lab)
                if light:
                    score = _contour_score(light, lab, border_med, (h, w)) + bonus - 1.0
                    if score > relaxed_score:
                        relaxed_best, relaxed_score = light, score
    chosen = best or relaxed_best
    return _filter_fragments(chosen, (h, w), min_area)


def put_label(img, text: str, org, color, scale: float = 0.56):
    ih, iw = img.shape[:2]
    x, y = int(org[0]), int(org[1])
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(0, min(x, max(0, iw - tw - 10)))
    y = max(th + 8, min(y, ih - bl - 2))
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 8, y + bl - 2), color, -1)
    cv2.putText(img, text, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)


def overlay_mask(img, mask, color, alpha: float = 0.38):
    if mask is None or not np.any(mask):
        return img
    m = mask > 0
    tint = np.empty_like(img[m], dtype=np.float32)
    tint[:] = color
    img[m] = np.clip(img[m].astype(np.float32) * (1.0 - alpha) + tint * alpha, 0, 255).astype(np.uint8)
    return img
