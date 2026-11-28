import cv2
import numpy as np


def find_heated_boards(ir, hotspots, min_side=8, max_side=100,
                       min_fill=0.65):
    """Return candidate polygons in IR coordinates, plus Canny edges."""
    gray = cv2.bilateralFilter(ir, 5, 30, 30)
    edges = cv2.Canny(gray, 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        _, (w, h), _ = cv2.minAreaRect(contour)
        if not (min_side <= min(w, h) and max(w, h) <= max_side):
            continue
        if area / (w * h) < min_fill:
            continue
        if max(w, h) / min(w, h) > 4:
            continue
        hull = cv2.convexHull(contour).astype(np.float32)
        if any(cv2.pointPolygonTest(hull, tuple(map(float, p)), False) >= 0
               for p in hotspots):
            candidates.append(hull)

    # Outer contours first; suppress nested/duplicate contours.
    candidates.sort(key=cv2.contourArea, reverse=True)
    boards = []
    for hull in candidates:
        area = cv2.contourArea(hull)
        duplicate = False
        for other in boards:
            overlap, _ = cv2.intersectConvexConvex(hull, other)
            if overlap / min(area, cv2.contourArea(other)) > 0.7:
                duplicate = True
                break
        if not duplicate:
            boards.append(hull)
    boards.sort(key=lambda c: cv2.boundingRect(c)[0])
    return boards, edges
