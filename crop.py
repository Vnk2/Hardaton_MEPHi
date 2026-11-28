import cv2
import numpy as np


def crop_board(rgb, contour_rgb, padding=10):
    """Crop original RGB around projected contour, with a small margin."""
    contour = np.asarray(contour_rgb, dtype=np.float32).reshape(-1, 2)
    if len(contour) < 3 or not np.isfinite(contour).all():
        return None
    x, y, w, h = cv2.boundingRect(contour)
    height, width = rgb.shape[:2]
    x1, y1 = max(0, x - padding), max(0, y - padding)
    x2, y2 = min(width, x + w + padding), min(height, y + h + padding)
    if x1 >= x2 or y1 >= y2:
        return None
    return rgb[y1:y2, x1:x2].copy()
