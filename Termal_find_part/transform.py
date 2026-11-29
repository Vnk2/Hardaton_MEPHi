from pathlib import Path
import numpy as np

FOLDER = Path(__file__).resolve().parent


def load_transform(path=FOLDER / 'calibration.npy'):
    H = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Некорректная матрица гомографии')
    return H


def transform_hotspots(points, H):
    """Преобразует массив Nx2; недопустимые проекции получают NaN."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    H = np.asarray(H, dtype=np.float64)
    H = H / np.linalg.norm(H)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ H.T
    d = homogeneous[:, 2]
    valid = np.isfinite(homogeneous).all(axis=1) & (np.abs(d) > 1e-12)
    result = np.full((len(points), 2), np.nan, dtype=np.float64)
    result[valid] = homogeneous[valid, :2] / d[valid, None]
    return result
