"""Modul 2 - Smart Frying Monitoring.
Memantau tingkat kematangan gethuk goreng berdasarkan colorimetri CIELAB 3D
terhadap standar golden brown, deteksi tiap potong di wajan, kurva tren,
dan notifikasi audio dua tahap."""
import time
from collections import deque
import cv2
import numpy as np
from .config import FryingCfg
from .ml import extract_features, load_model
from .vision import AMBER, BLUE, GREEN, RED, Result, assess_quality, put_label, resize_max

STATUS = {
    "raw": ("BELUM MATANG", BLUE, "warn"),
    "ripe": ("MATANG - ANGKAT SEKARANG", GREEN, "ok"),
    "burnt": ("TERLALU MATANG / GOSONG", RED, "bad"),
    "none": ("GETHUK TIDAK TERLIHAT", AMBER, "warn"),
}


def gethuk_mask(bgr, min_piece_area: int = 500):
    """Segmentasi gethuk di dalam wajan/minyak dari kuning pucat hingga cokelat gosong."""
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)
    b_ch = lab[..., 2] - 128.0

    # Gethuk mentah/golden cenderung lebih terang atau hangat; gethuk gosong cokelat gelap bulat
    hsv_warm = cv2.inRange(hsv, (2, 42, 18), (36, 255, 255)) > 0
    lab_warm = (b_ch > 6.5) & (L > 8.0) & (hsv[..., 1] > 24)
    m = (hsv_warm | lab_warm).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)

    if min_piece_area > 0:
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned = np.zeros_like(m)
        kept = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_piece_area:
                continue
            _, _, w, h = cv2.boundingRect(c)
            if max(w, h) / max(min(w, h), 1) > 4.2:
                continue
            kept.append(c)
        if kept:
            cv2.drawContours(cleaned, kept, -1, 255, -1)
            m = cleaned
    return m


def doneness_index(L: float, cfg: FryingCfg) -> float:
    if L >= cfg.l_golden:
        denom = max(cfg.l_raw - cfg.l_golden, 1e-3)
        return (cfg.l_raw - L) / denom
    denom = max(cfg.l_golden - cfg.l_burnt, 1e-3)
    return 1.0 + (cfg.l_golden - L) / denom


def color_distance_golden(L: float, a: float, b: float, cfg: FryingCfg) -> float:
    return float(np.sqrt((L - cfg.l_golden) ** 2 + 0.65 * (a - cfg.a_golden) ** 2 + 0.65 * (b - cfg.b_golden) ** 2))


def classify_index(idx: float, burnt_ratio: float, cfg: FryingCfg) -> str:
    if burnt_ratio >= cfg.burnt_ratio_bad or idx > cfg.ripe_high:
        return "burnt"
    if idx >= cfg.ripe_low:
        return "ripe"
    return "raw"


def _crop_roi(bgr, roi):
    if roi is None:
        return bgr, (0, 0)
    h, w = bgr.shape[:2]
    x1 = max(0, min(w - 10, int(roi[0] * w)))
    y1 = max(0, min(h - 10, int(roi[1] * h)))
    x2 = max(x1 + 10, min(w, int(roi[2] * w)))
    y2 = max(y1 + 10, min(h, int(roi[3] * h)))
    return bgr[y1:y2, x1:x2], (x1, y1)


def _draw_banner(img, label, color, idx, delta_e, extra_txt=""):
    put_label(img, label, (10, 30), color, 0.78)
    sub = f"indeks {idx:.2f} (1.00 = golden) | dE {delta_e:.1f}"
    if extra_txt:
        sub = f"{sub} | {extra_txt}"
    put_label(img, sub, (10, 62), (75, 75, 75), 0.52)


def analyze_frame(bgr, cfg: FryingCfg = None, roi=None):
    cfg = cfg or FryingCfg()
    bgr = resize_max(bgr, 800)
    quality = assess_quality(bgr)
    out = bgr.copy()

    sub_bgr, (ox, oy) = _crop_roi(bgr, roi)
    if roi is not None:
        sh, sw = sub_bgr.shape[:2]
        cv2.rectangle(out, (ox, oy), (ox + sw, oy + sh), (200, 200, 200), 2)

    mask = gethuk_mask(sub_bgr, min_piece_area=cfg.min_piece_area)
    frac = float((mask > 0).mean())
    if frac < cfg.min_fg_ratio:
        label, color, level = STATUS["none"]
        put_label(out, label, (10, 30), color, 0.78)
        return Result("frying", label, level, out, [], dict(status="none", fg=round(frac, 3), quality=quality)), None

    lab = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L_map = lab[..., 0] * (100.0 / 255.0)
    a_map = lab[..., 1] - 128.0
    b_map = lab[..., 2] - 128.0

    m = mask > 0
    mean_L = float(np.median(L_map[m]))
    mean_a = float(np.median(a_map[m]))
    mean_b = float(np.median(b_map[m]))
    burnt_ratio = float((L_map[m] < cfg.burnt_pixel_l).mean())
    idx = doneness_index(mean_L, cfg)
    de = color_distance_golden(mean_L, mean_a, mean_b, cfg)
    status = classify_index(idx, burnt_ratio, cfg)

    clf = load_model("frying") if cfg.use_ml else None
    engine = "Hybrid ML + CIELAB" if clf is not None else "CIELAB 3D"
    if clf is not None:
        ml_pred, ml_conf, _ = clf.predict(extract_features(sub_bgr, mask))
        mapped = {"belum_matang": "raw", "matang": "ripe", "terlalu_matang": "burnt"}.get(ml_pred)
        if mapped and ml_conf >= 0.78:
            status = mapped

    label, color, level = STATUS[status]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    items = []
    for p_idx, c in enumerate(sorted(cnts, key=cv2.contourArea, reverse=True), start=1):
        area = int(cv2.contourArea(c))
        if area < cfg.min_piece_area:
            continue
        pm = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(pm, [c], -1, 255, -1)
        pm_b = pm > 0
        p_L = float(np.median(L_map[pm_b]))
        p_burnt = float((L_map[pm_b] < cfg.burnt_pixel_l).mean())
        p_idx_val = doneness_index(p_L, cfg)
        p_st = classify_index(p_idx_val, p_burnt, cfg)
        _, p_col, _ = STATUS[p_st]
        c_shifted = c + np.array([[[ox, oy]]], dtype=c.dtype)
        cv2.drawContours(out, [c_shifted], -1, p_col, 2)
        items.append(dict(piece=p_idx, status=p_st, index=round(p_idx_val, 2), L=round(p_L, 1),
                          burnt_ratio=round(p_burnt, 3), box=cv2.boundingRect(c_shifted)))

    _draw_banner(out, label, color, idx, de, f"{len(items)} potong" if items else "")
    return (
        Result(
            "frying", label, level, out, items,
            dict(
                status=status,
                index=round(idx, 2),
                L=round(mean_L, 1),
                a=round(mean_a, 1),
                b=round(mean_b, 1),
                delta_e=round(de, 1),
                burnt_ratio=round(burnt_ratio, 3),
                fg=round(frac, 3),
                pieces=len(items),
                engine=engine,
                quality=quality,
            ),
        ),
        idx,
    )


class FryingMonitor:
    """Pemantau berurutan untuk webcam dengan penghalusan indeks & alarm 2 tahap."""
    def __init__(self, cfg: FryingCfg = None, roi=None):
        self.cfg = cfg or FryingCfg()
        self.roi = roi
        self.hist = deque(maxlen=self.cfg.smooth_window)
        self.times = deque(maxlen=self.cfg.smooth_window)
        self.streak = 0
        self.last_alert_status = None
        self.timeline = []

    def reset(self):
        self.hist.clear()
        self.times.clear()
        self.streak = 0
        self.last_alert_status = None
        self.timeline.clear()

    def update(self, bgr):
        res, idx = analyze_frame(bgr, self.cfg, roi=self.roi)
        alert = False
        if idx is None:
            self.streak = 0
            return res, alert

        now = time.monotonic()
        self.hist.append(idx)
        self.times.append(now)
        smooth = float(np.median(self.hist))
        status = classify_index(smooth, res.metrics["burnt_ratio"], self.cfg)
        res.metrics["index_smooth"] = round(smooth, 2)
        res.metrics["status"] = status
        res.verdict, color, res.level = STATUS[status]

        rate = 0.0
        if len(self.hist) >= 2:
            dt = max(self.times[-1] - self.times[0], 1e-3)
            rate = (self.hist[-1] - self.hist[0]) / dt
        res.metrics["rate"] = round(rate, 3)

        extra = "HAMPIR MATANG - siap angkat" if (status == "raw" and smooth >= self.cfg.warn_ahead_index) else ""
        res.metrics["near_ripe"] = bool(extra)
        _draw_banner(res.annotated, res.verdict, color, smooth, res.metrics.get("delta_e", 0.0), extra)
        self.timeline.append(dict(t=len(self.timeline) + 1, index=round(smooth, 3), status=status))

        if status in ("ripe", "burnt"):
            self.streak += 1
        else:
            self.streak = 0
            self.last_alert_status = None

        if self.streak >= self.cfg.stable_frames:
            if self.last_alert_status is None or (self.last_alert_status == "ripe" and status == "burnt"):
                alert = True
                self.last_alert_status = status

        return res, alert


def calibrate_golden(bgr_list, cfg: FryingCfg):
    Ls, As, Bs = [], [], []
    for bgr in bgr_list:
        bgr = resize_max(bgr, 800)
        m = gethuk_mask(bgr, min_piece_area=cfg.min_piece_area) > 0
        if m.mean() < cfg.min_fg_ratio:
            continue
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        Ls.append(float(np.median(lab[..., 0][m] * (100.0 / 255.0))))
        As.append(float(np.median(lab[..., 1][m] - 128.0)))
        Bs.append(float(np.median(lab[..., 2][m] - 128.0)))
    if Ls:
        cfg.l_golden = round(float(np.mean(Ls)), 1)
        cfg.a_golden = round(float(np.mean(As)), 1)
        cfg.b_golden = round(float(np.mean(Bs)), 1)
    return cfg, Ls
