import cv2
import numpy as np
from pathlib import Path

FOLDER = Path(__file__).resolve().parent


def load_transform():
    H = np.load(str(FOLDER / "calibration.npy"))
    return H


def transform_hotspots(hotspots, H):

    if len(hotspots) == 0:
        return np.empty((0, 2), dtype=np.float32)

    points = np.float32(hotspots).reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(points, H)

    return transformed.reshape(-1, 2)