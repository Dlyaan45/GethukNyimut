"""Modul 3 - Smart Dough Defect Detection.
Mendeteksi retakan, lubang, dan indikasi bocornya isian pada adonan gethuk sebelum digoreng
memakai kombinasi referensi permukaan lokal, Black-Hat, dan model ML terlatih."""
import cv2
import numpy as np
from .config import DoughCfg
from .ml import extract_features, load_model
from .vision import (
    AMBER, GREEN, RED, Result,
    assess_quality, foreground_contours, normalize_lighting,
    overlay_mask, put_label, resize_max,
)

VERDICT = {
    "baik": ("ADONAN BAIK - boleh digoreng", "ok"),
    "retak": ("ADONAN RETAK - bentuk ulang", "bad"),
    "berlubang": ("ADONAN BERLUBANG - bentuk ulang", "bad"),
    "none": ("Adonan tidak terdeteksi. Periksa kamera dan latar.", "warn"),
}


def _normalized_surface_ref(gray, mask_float, ksize: int):
    num = cv2.GaussianBlur(gray.astype(np.float32) * mask_float, (ksize, ksize), 0)
    den = cv2.GaussianBlur(mask_float, (ksize, ksize), 0) + 1e-5
    return num / den


def _analyze_dough(bgr, mask, contour, cfg: DoughCfg, clf=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_map = lab[..., 0] * (100.0 / 255.0)
    a_map = lab[..., 1] - 128.0
    b_map = lab[..., 2] - 128.0

    area = int(mask.sum() // 255)
    r = float(np.sqrt(max(area, 1) / np.pi))
    k_erode = max(3, int(r * cfg.edge_erode_frac * 2) | 1)
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode)))
    m = inner > 0
    if m.sum() < 80:
        return "baik", [], dict(area=area, solidity=1.0, filling_leak=False, score=100), None

    k_bg = max(31, min(81, int(r * 0.45) | 1))
    ref = _normalized_surface_ref(gray, (mask > 0).astype(np.float32), k_bg)
    local_diff = ref - gray.astype(np.float32)

    k_bh = max(17, min(55, int(r * 0.30) | 1))
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bh, k_bh))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel).astype(np.float32)

    dark_bool = ((local_diff > cfg.dark_delta) | (blackhat > cfg.blackhat_delta)) & m
    dark = dark_bool.astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects = []
    defect_mask = np.zeros(mask.shape, np.uint8)
    min_def_area = max(cfg.min_defect_area_px, cfg.min_defect_area_frac * area)
    filling_leak = False

    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_def_area:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / (per * per + 1e-6)
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        aspect = max(w, h) / (min(w, h) + 1e-6)
        if aspect >= cfg.crack_aspect or circ < cfg.hole_circularity * 0.6:
            kind = "retak"
        elif circ >= cfg.hole_circularity and a >= cfg.hole_min_area_frac * area:
            kind = "berlubang"
        else:
            continue

        dm = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(dm, [c], -1, 255, -1)
        dm_b = dm > 0
        med_L = float(np.median(L_map[dm_b]))
        med_a = float(np.median(a_map[dm_b]))
        med_b = float(np.median(b_map[dm_b]))
        is_filling = bool(med_L < cfg.filling_l_max and (med_a > 2.0 or med_b > 4.0))
        if is_filling:
            filling_leak = True

        cv2.drawContours(defect_mask, [c], -1, 255, -1)
        defects.append(dict(kind=kind, contour=c, area=int(a), filling_leak=is_filling))

    hull_a = cv2.contourArea(cv2.convexHull(contour))
    solidity = area / (hull_a + 1e-6)
    if solidity < cfg.solidity_bad and not defects:
        defects.append(dict(kind="retak", contour=None, area=0, filling_leak=False))

    kinds = {d["kind"] for d in defects}
    verdict = "retak" if "retak" in kinds else ("berlubang" if "berlubang" in kinds else "baik")

    ml_pred, ml_conf = None, None
    if clf is not None:
        ml_pred, ml_conf, _ = clf.predict(extract_features(bgr, mask))
        if verdict == "baik" and ml_pred in ("retak", "berlubang") and ml_conf >= 0.72:
            verdict = ml_pred

    defect_ratio = sum(d["area"] for d in defects) / max(area, 1)
    score = 100 if verdict == "baik" else int(round(max(5.0, 68.0 - defect_ratio * 800.0 - (15.0 if filling_leak else 0.0))))

    return verdict, defects, dict(
        area=area,
        solidity=round(float(solidity), 3),
        defect_count=len(defects),
        filling_leak=filling_leak,
        score=score,
        ml_pred=ml_pred,
        ml_conf=round(ml_conf, 3) if ml_conf is not None else None,
    ), defect_mask


def analyze(bgr, cfg: DoughCfg = None) -> Result:
    cfg = cfg or DoughCfg()
    bgr = resize_max(bgr)
    quality = assess_quality(bgr)
    proc = normalize_lighting(bgr)
    out = bgr.copy()

    clf = load_model("dough") if cfg.use_ml else None
    engine = "Hybrid ML + OpenCV" if clf is not None else "OpenCV Adaptif"

    cnts = foreground_contours(proc, min_area=cfg.min_dough_area)
    if not cnts:
        text, level = VERDICT["none"]
        return Result("dough", text, level, out, [], dict(engine=engine, verdict="none", quality=quality))

    items = []
    worst = "baik"
    any_leak = False
    for idx_d, c in enumerate(cnts, start=1):
        pm = np.zeros(proc.shape[:2], np.uint8)
        cv2.drawContours(pm, [c], -1, 255, -1)
        v, defects, met, def_mask = _analyze_dough(proc, pm, c, cfg, clf=clf)
        if met.get("filling_leak"):
            any_leak = True
        col = GREEN if v == "baik" else RED
        overlay_mask(out, def_mask, RED, alpha=0.45)
        cv2.drawContours(out, [c], -1, col, 3)

        for d in defects:
            if d["contour"] is not None:
                cv2.drawContours(out, [d["contour"]], -1, AMBER, 2)
                dx, dy, dw, dh = cv2.boundingRect(d["contour"])
                cv2.rectangle(out, (dx - 4, dy - 4), (dx + dw + 4, dy + dh + 4), AMBER, 2)
                tag = "ISIAN BOCOR" if d.get("filling_leak") else ("RETAK" if d["kind"] == "retak" else "LUBANG")
                put_label(out, tag, (dx, dy), AMBER, 0.42)

        x, y, w, h = cv2.boundingRect(c)
        lbl = f"#{idx_d} {v.upper()}" + (f" ({len(defects)} cacat)" if defects else "")
        put_label(out, lbl, (x, y), col, 0.56)
        items.append(dict(kind=v, defects=[d["kind"] for d in defects], box=(x, y, w, h), **met))
        if v != "baik":
            worst = "retak" if (v == "retak" or worst == "retak") else "berlubang"

    n_bad = sum(i["kind"] != "baik" for i in items)
    text, level = VERDICT[worst]
    if any_leak and worst != "baik":
        text += " (indikasi isian terlihat!)"
    if len(items) > 1:
        text = f"{n_bad} dari {len(items)} adonan bermasalah" if n_bad else f"Semua {len(items)} adonan baik"

    return Result(
        "dough", text, level, out, items,
        dict(engine=engine, verdict=worst, total=len(items),
             bermasalah=n_bad, filling_leak=any_leak, quality=quality),
    )
