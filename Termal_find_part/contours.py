import cv2
import numpy as np


def find_heated_boards(ir, hotspots, min_side=8, max_side=100,
                       min_fill=0.65):
    """Return candidate polygons in IR coordinates, plus diagnostic edges."""
    gray = cv2.bilateralFilter(ir, 5, 30, 30)
    edges = cv2.Canny(gray, 40, 120)

    def contains(hull, p):
        return cv2.pointPolygonTest(
            hull, tuple(map(float, p)), False
        ) >= 0

    def find_candidates(edge_image, points):
        contours, _ = cv2.findContours(
            edge_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            _, (w, h), _ = cv2.minAreaRect(contour)
            if min(w, h) <= 0:
                continue
            if not (min_side <= min(w, h) and max(w, h) <= max_side):
                continue
            if area / (w * h) < min_fill:
                continue
            if max(w, h) / min(w, h) > 4:
                continue
            hull = cv2.convexHull(contour).astype(np.float32)
            if any(contains(hull, p) for p in points):
                candidates.append(hull)
        return sorted(candidates, key=cv2.contourArea, reverse=True)

    def is_duplicate(hull, boards):
        area = cv2.contourArea(hull)
        for other in boards:
            overlap, _ = cv2.intersectConvexConvex(hull, other)
            if overlap / min(area, cv2.contourArea(other)) > 0.7:
                return True
        return False

    # 1. Preserve the original algorithm and its successful detections.
    boards = []
    for hull in find_candidates(edges, hotspots):
        if not is_duplicate(hull, boards):
            boards.append(hull)

    # 2. Recover missed boards by closing small gaps in Canny edges.
    missing = [p for p in hotspots
               if not any(contains(b, p) for b in boards)]
    diagnostic_edges = edges
    if missing:
        kernel = np.ones((3, 3), dtype=np.uint8)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        diagnostic_edges = closed
        for hull in find_candidates(closed, missing):
            if not any(contains(hull, p) for p in missing):
                continue
            if is_duplicate(hull, boards):
                continue
            # Do not combine an already detected board with a new one.
            if any(contains(hull, p) and any(contains(b, p) for b in boards)
                   for p in hotspots):
                continue
            boards.append(hull)
            missing = [p for p in missing if not contains(hull, p)]
            if not missing:
                break

    boards.sort(key=lambda c: cv2.boundingRect(c)[0])
    return boards, diagnostic_edges
