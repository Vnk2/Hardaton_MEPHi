import cv2
import numpy as np


def _contains(contour, point):
    return cv2.pointPolygonTest(contour, point, False) >= 0


def _add_boards(edges, points, boards, min_side, max_side, min_fill):
    contours = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[-2]
    candidates = []

    for contour in contours:
        _, (width, height), _ = cv2.minAreaRect(contour)
        short, long = sorted((width, height))

        if short <= 0 or short < min_side or long > max_side:
            continue
        if long / short > 4:
            continue
        if cv2.contourArea(contour) < min_fill * width * height:
            continue

        hull = cv2.convexHull(contour).astype(np.float32)
        if any(_contains(hull, point) for point in points):
            candidates.append(hull)

    candidates.sort(key=cv2.contourArea, reverse=True)
    for hull in candidates:
        area = cv2.contourArea(hull)
        for board in boards:
            overlap, _ = cv2.intersectConvexConvex(hull, board)
            if overlap > 0.7 * min(area, cv2.contourArea(board)):
                break
        else:
            boards.append(hull)


def find_heated_boards(ir, hotspots, min_side=8, max_side=100, min_fill=0.65):
    """Return convex board contours in IR coordinates and diagnostic edges."""
    gray = cv2.bilateralFilter(ir, 5, 30, 30)
    edges = cv2.Canny(gray, 40, 120)
    points = [tuple(map(float, point)) for point in hotspots]
    boards = []
    _add_boards(edges, points, boards, min_side, max_side, min_fill)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for low, high in ((40, 120), (20, 60)):
        missing = [
            point for point in points
            if not any(_contains(board, point) for board in boards)
        ]
        if not missing:
            break

        retry_edges = cv2.morphologyEx(
            cv2.Canny(gray, low, high), cv2.MORPH_CLOSE, kernel
        )
        _add_boards(retry_edges, missing, boards, min_side, max_side, min_fill)
        edges = cv2.bitwise_or(edges, retry_edges)

    boards.sort(key=lambda contour: cv2.boundingRect(contour)[0])
    return boards, edges