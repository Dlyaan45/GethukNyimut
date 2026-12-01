"""Mesin pembelajaran terawasi ringan (pure NumPy + OpenCV) untuk melatih dan
menjalankan klasifikasi gambar singkong, adonan, dan penggorengan langsung dari
dataset terkurasi di `data/dataset/` tanpa ketergantungan berat."""
from pathlib import Path
import cv2
import numpy as np
from .vision import foreground_contours, resize_max

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def extract_features(bgr, mask=None) -> np.ndarray:
    """Ekstrak vektor fitur visual 26-dimensi (CIELAB, HSV, tekstur, serat, retak, bercak)."""
    smooth_bgr = cv2.GaussianBlur(bgr, (5, 5), 0)
    lab = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    L = lab[..., 0] * (100.0 / 255.0)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    if mask is None:
        h, w = gray.shape
        m = np.zeros((h, w), bool)
        m[h // 10 : 9 * h // 10, w // 10 : 9 * w // 10] = True
    else:
        inner = cv2.erode(mask, np.ones((7, 7), np.uint8))
        m = (inner > 0) if np.any(inner > 0) else (mask > 0)
        if not np.any(m):
            m = np.ones_like(gray, dtype=bool)

    Lm, am, bm = L[m], a[m], b[m]
    sm, vm = hsv[..., 1][m].astype(np.float32), hsv[..., 2][m].astype(np.float32)

    L_p10, L_p25, L_p50, L_p75, L_p90 = np.percentile(Lm, [10, 25, 50, 75, 90])
    a_p15, a_p50, a_p85 = np.percentile(am, [15, 50, 85])
    b_p15, b_p50, b_p85 = np.percentile(bm, [15, 50, 85])

    rot_frac = float(((vm < 80) | (Lm < 48.0)).mean())
    dark_drop = float((((L_p75 - Lm) > 32.0) & (Lm < 60.0)).mean())
    brown_stain = float((((am > 9.0) & (Lm < 76.0)) | ((am > 6.0) & (Lm < 58.0))).mean())

    g_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(g_blur, 70, 165)
    edge_density = float((edges[m] > 0).mean())

    gx = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)[m]

    bh_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    bh = cv2.morphologyEx(g_blur, cv2.MORPH_BLACKHAT, bh_k).astype(np.float32)[m]

    feats = np.array([
        L_p10 / 100.0, L_p25 / 100.0, L_p50 / 100.0, L_p75 / 100.0, L_p90 / 100.0, float(np.std(Lm)) / 40.0,
        a_p15 / 50.0, a_p50 / 50.0, a_p85 / 50.0, float(np.std(am)) / 25.0,
        b_p15 / 50.0, b_p50 / 50.0, b_p85 / 50.0, float(np.std(bm)) / 25.0,
        float(np.median(sm)) / 255.0, float(np.percentile(sm, 85)) / 255.0,
        float(np.percentile(vm, 15)) / 255.0, float(np.median(vm)) / 255.0,
        rot_frac, dark_drop, brown_stain,
        edge_density * 5.0,
        float(np.mean(grad)) / 60.0, float(np.percentile(grad, 90)) / 120.0,
        float(np.mean(bh)) / 25.0, float(np.percentile(bh, 95)) / 60.0,
    ], dtype=np.float32)
    return feats


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / (np.sum(e, axis=1, keepdims=True) + 1e-9)


class VisualClassifier:
    """Klasifikator ensemble Logistic Regression + Cosine Centroid."""
    def __init__(self, classes, mean, std, W, b, centroids):
        self.classes = list(classes)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.W = W.astype(np.float32)
        self.b = b.astype(np.float32)
        self.centroids = centroids.astype(np.float32)

    @classmethod
    def fit(cls, X: np.ndarray, y_idx: np.ndarray, classes: list[str], steps: int = 400, lr: float = 0.45, reg: float = 0.015):
        mean = X.mean(axis=0)
        std = np.maximum(X.std(axis=0), 1e-3)
        Xn = (X - mean) / std

        n, d = Xn.shape
        k = len(classes)
        W = np.zeros((d, k), dtype=np.float32)
        b = np.zeros((1, k), dtype=np.float32)
        Y = np.eye(k, dtype=np.float32)[y_idx]

        # Bobot kelas seimbang bila jumlah sampel antar kelas berbeda
        counts = np.bincount(y_idx, minlength=k).astype(np.float32)
        class_w = (n / (k * np.maximum(counts, 1.0)))[y_idx][:, None]

        for _ in range(steps):
            probs = _softmax(Xn @ W + b)
            err = (probs - Y) * class_w / n
            dW = Xn.T @ err + reg * W
            db = np.sum(err, axis=0, keepdims=True)
            W -= lr * dW
            b -= lr * db

        centroids = np.zeros((k, d), dtype=np.float32)
        for ci in range(k):
            pts = Xn[y_idx == ci]
            if len(pts):
                c = pts.mean(axis=0)
                centroids[ci] = c / (np.linalg.norm(c) + 1e-8)

        return cls(classes, mean, std, W, b, centroids)

    def predict_proba(self, feat: np.ndarray) -> dict[str, float]:
        x = ((feat.reshape(1, -1) - self.mean) / self.std).astype(np.float32)
        p_lr = _softmax(x @ self.W + self.b)[0]
        x_unit = x / (np.linalg.norm(x) + 1e-8)
        sim = (x_unit @ self.centroids.T) * 3.5
        p_cen = _softmax(sim)[0]
        p = 0.80 * p_lr + 0.20 * p_cen
        return {c: float(p[i]) for i, c in enumerate(self.classes)}

    def predict(self, feat: np.ndarray) -> tuple[str, float, dict[str, float]]:
        probs = self.predict_proba(feat)
        best = max(probs, key=probs.get)
        return best, probs[best], probs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            classes=np.array(self.classes, dtype=object),
            mean=self.mean,
            std=self.std,
            W=self.W,
            b=self.b,
            centroids=self.centroids,
        )

    @classmethod
    def load(cls, path: Path):
        data = np.load(path, allow_pickle=True)
        return cls(
            classes=[str(c) for c in data["classes"].tolist()],
            mean=data["mean"],
            std=data["std"],
            W=data["W"],
            b=data["b"],
            centroids=data["centroids"],
        )


_MODEL_CACHE: dict[str, tuple[float, VisualClassifier]] = {}


def clear_model_cache():
    _MODEL_CACHE.clear()


def load_model(module: str) -> VisualClassifier | None:
    p = MODELS_DIR / f"{module}.npz"
    if not p.exists():
        _MODEL_CACHE.pop(module, None)
        return None
    mtime = p.stat().st_mtime
    cached = _MODEL_CACHE.get(module)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        clf = VisualClassifier.load(p)
        _MODEL_CACHE[module] = (mtime, clf)
        return clf
    except Exception:
        return None


def _extract_image_feature_for_module(module: str, bgr: np.ndarray) -> np.ndarray:
    bgr = resize_max(bgr, 640)
    if module in ("cassava", "dough"):
        cnts = foreground_contours(bgr, min_area=800)
        if cnts:
            mask = np.zeros(bgr.shape[:2], np.uint8)
            cv2.drawContours(mask, cnts, -1, 255, -1)
            return extract_features(bgr, mask)
    return extract_features(bgr, None)


def train_module(module: str, dataset_dir: Path = None) -> dict:
    """Latih model VisualClassifier dari folder `data/dataset/<module>/<kelas>/`."""
    base = (Path(dataset_dir) if dataset_dir is not None else (ROOT / "data" / "dataset")) / module
    if not base.exists():
        raise ValueError(f"Folder dataset untuk modul '{module}' belum ada: {base}")

    classes = sorted([d.name for d in base.iterdir() if d.is_dir()])
    X_list, y_list = [], []
    per_class = {}

    for ci, cname in enumerate(classes):
        files = sorted([f for f in (base / cname).iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS])
        cnt = 0
        for f in files:
            bgr = cv2.imread(str(f))
            if bgr is None:
                continue
            X_list.append(_extract_image_feature_for_module(module, bgr))
            y_list.append(ci)
            cnt += 1
        if cnt > 0:
            per_class[cname] = cnt

    # Buang kelas kosong dan indeks ulang
    active_classes = [c for c in classes if per_class.get(c, 0) > 0]
    if len(active_classes) < 2:
        raise ValueError(f"Butuh minimal 2 kelas berisi gambar untuk melatih '{module}'. Ditemukan: {per_class}")

    remap = {classes.index(c): i for i, c in enumerate(active_classes)}
    X = np.vstack(X_list)
    y = np.array([remap[yi] for yi in y_list], dtype=np.int64)

    # Validasi stratified 80/20
    rng = np.random.default_rng(42)
    train_idx, val_idx = [], []
    for ci in range(len(active_classes)):
        idxs = np.where(y == ci)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(0.2 * len(idxs)))) if len(idxs) >= 5 else 0
        val_idx.extend(idxs[:n_val].tolist())
        train_idx.extend(idxs[n_val:].tolist())

    val_acc = None
    conf_mat = None
    if val_idx and train_idx:
        clf_eval = VisualClassifier.fit(X[train_idx], y[train_idx], active_classes)
        k = len(active_classes)
        conf_mat = np.zeros((k, k), dtype=int)
        correct = 0
        for vi in val_idx:
            pred, _, _ = clf_eval.predict(X[vi])
            pi = active_classes.index(pred)
            conf_mat[y[vi], pi] += 1
            if pi == y[vi]:
                correct += 1
        val_acc = round(correct / len(val_idx), 4)

    # Latih model final memakai seluruh data terkurasi
    clf_final = VisualClassifier.fit(X, y, active_classes)
    train_correct = sum(1 for i in range(len(y)) if clf_final.predict(X[i])[0] == active_classes[y[i]])
    train_acc = round(train_correct / len(y), 4)

    out_path = MODELS_DIR / f"{module}.npz"
    clf_final.save(out_path)
    clear_model_cache()

    return dict(
        module=module,
        classes=active_classes,
        per_class=per_class,
        total_samples=len(y),
        train_accuracy=train_acc,
        val_accuracy=val_acc,
        confusion_matrix=conf_mat.tolist() if conf_mat is not None else None,
        model_path=str(out_path),
    )
