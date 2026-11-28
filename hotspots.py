import cv2
import numpy as np


def find_hotspots(ir, threshold=200, min_area=20):

    blur = cv2.GaussianBlur(ir, (5, 5), 0)

    _, mask = cv2.threshold(
        blur, threshold, 255, cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE, (7, 7)
)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask)
    )

    hotspots = []

    for i in range(1, n):

        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            hotspots.append(centers[i])

    return np.float32(hotspots).reshape(-1, 2), mask