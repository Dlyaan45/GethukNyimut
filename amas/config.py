"""Konfigurasi terpusat dan kalibrasi ambang batas untuk seluruh modul AMAS-CV."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CALIB_FILE = ROOT / "data" / "calibration.json"


@dataclass
class CassavaCfg:
    min_piece_area: int = 1200
    rot_v_max: int = 80
    rot_l_max: float = 48.0
    rot_delta_l: float = 34.0
    rot_ratio_bad: float = 0.08
    rot_ratio_warn: float = 0.03
    fiber_bad: float = 0.075
    fiber_warn: float = 0.042
    discolor_bad: float = 0.30
    discolor_warn: float = 0.16
    discolor_delta_ab: float = 18.0
    shine_warn: float = 0.16
    use_ml: bool = True


@dataclass
class FryingCfg:
    l_raw: float = 76.0
    l_golden: float = 55.0
    l_burnt: float = 30.0
    a_golden: float = 13.0
    b_golden: float = 40.0
    ripe_low: float = 0.82
    ripe_high: float = 1.32
    burnt_pixel_l: float = 34.0
    burnt_ratio_bad: float = 0.12
    min_fg_ratio: float = 0.015
    min_piece_area: int = 500
    stable_frames: int = 3
    smooth_window: int = 5
    warn_ahead_index: float = 0.70
    use_ml: bool = True


@dataclass
class DoughCfg:
    min_dough_area: int = 2500
    edge_erode_frac: float = 0.08
    dark_delta: float = 28.0
    blackhat_delta: float = 16.0
    min_defect_area_frac: float = 0.0008
    min_defect_area_px: int = 20
    hole_circularity: float = 0.45
    hole_min_area_frac: float = 0.004
    crack_aspect: float = 2.3
    solidity_bad: float = 0.88
    filling_l_max: float = 48.0
    use_ml: bool = True


@dataclass
class QualityCfg:
    min_brightness: float = 30.0
    max_brightness: float = 238.0
    min_sharpness: float = 20.0
    max_glare_ratio: float = 0.20


@dataclass
class Config:
    cassava: CassavaCfg = field(default_factory=CassavaCfg)
    frying: FryingCfg = field(default_factory=FryingCfg)
    dough: DoughCfg = field(default_factory=DoughCfg)
    quality: QualityCfg = field(default_factory=QualityCfg)


def load_config() -> Config:
    cfg = Config()
    if CALIB_FILE.exists():
        try:
            data = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
            for sec in ("cassava", "frying", "dough", "quality"):
                for k, v in data.get(sec, {}).items():
                    if hasattr(getattr(cfg, sec), k):
                        setattr(getattr(cfg, sec), k, v)
        except Exception:
            pass
    return cfg


def save_config(cfg: Config) -> None:
    CALIB_FILE.parent.mkdir(parents=True, exist_ok=True)
    CALIB_FILE.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")


def reset_config() -> Config:
    cfg = Config()
    save_config(cfg)
    return cfg
