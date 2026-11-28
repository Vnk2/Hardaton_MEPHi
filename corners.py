import cv2
import numpy as np
from pathlib import Path

FOLDER = Path(__file__).resolve().parent

REFERENCES = {
    "ir": ("ir_ref.png", [(231, 28), (461, 20)], 14),
    "rgb": ("rgb_ref.png", [(1009, 509), (1289, 500)], 20)
}


def find_holes(image, mode):

    filename, centers, radius = REFERENCES[mode]

    ref = cv2.imread(
        str(FOLDER / filename), cv2.IMREAD_GRAYSCALE
    )

    if ref is None:
        raise ValueError("Эталонный снимок не найден")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    h, w = gray.shape
    rh, rw = ref.shape

    points = []

    for x, y in centers:

        # Вырезаем шаблон отверстия
        template = ref[
            y-radius:y+radius+1,
            x-radius:x+radius+1
        ]

        # Предполагаемая область поиска
        cx = int(x * w / rw)
        cy = int(y * h / rh)

        dx = int(w * 0.09)
        dy = int(h * 0.10)

        x0 = max(0, cx - dx)
        y0 = max(0, cy - dy)

        roi = gray[
            y0:min(h, cy+dy+1),
            x0:min(w, cx+dx+1)
        ]

        best_score = -1
        best_point = None

        # Ищем отверстие в разных масштабах
        for scale in np.linspace(0.75, 1.30, 12):

            k = scale * w / rw

            resized = cv2.resize(
                template, None, fx=k, fy=k
            )

            th, tw = resized.shape

            if th > roi.shape[0] or tw > roi.shape[1]:
                continue

            matches = cv2.matchTemplate(
                roi, resized, cv2.TM_CCOEFF_NORMED
            )

            _, score, _, loc = cv2.minMaxLoc(matches)

            if score > best_score:
                best_score = score

                best_point = (
                    x0 + loc[0] + (tw-1)/2,
                    y0 + loc[1] + (th-1)/2
                )

        if best_point is None or best_score < 0.65:
            raise ValueError("Отверстие не найдено надежно")

        points.append(best_point)

    return np.float32(points)