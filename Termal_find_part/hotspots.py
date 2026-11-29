import cv2
import numpy as np


def find_hotspots(ir, threshold=200, min_area=20):
    """Центры связных горячих областей (x, y) и бинарная маска."""
    blur = cv2.GaussianBlur(ir, (5, 5), 0)
    _, mask = cv2.threshold(blur, threshold, 255, cv2.THRESH_BINARY)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    points = [centers[i] for i in range(1, n)
              if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return np.float32(points).reshape(-1, 2), mask
