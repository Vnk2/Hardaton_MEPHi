"""Линейный переход RGB -> метры, без второй гомографии."""
import json
from pathlib import Path
import numpy as np

FOLDER = Path(__file__).resolve().parent


def load_coordinates(path=FOLDER / 'coordinates.json', rgb_shape=None):
    path = Path(path)
    if not path.exists():
        return None
    config = json.loads(path.read_text(encoding='utf-8'))
    values = np.array([config[k] for k in ('x0', 'y0', 'w_px', 'h_px', 'w_m', 'h_m')], dtype=float)
    if not np.isfinite(values).all() or np.any(values[2:] <= 0):
        raise ValueError('Некорректные параметры координат')
    if rgb_shape is not None and config['rgb_size_wh'] != [rgb_shape[1], rgb_shape[0]]:
        raise ValueError('Размер RGB отличается от метрической разметки')
    return config


def pixels_to_meters(x, y, config):
    if config is None:
        return None, None
    X = (x-config['x0']) * config['w_m']/config['w_px']
    Y = (config['y0']-y) * config['h_m']/config['h_px']
    return float(X), float(Y)
