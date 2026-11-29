from pathlib import Path
import json
import cv2

from image_io import read_image
from ui_points import select_points

FOLDER = Path(__file__).resolve().parent


def main():

    rgb = read_image(FOLDER / "rgb.png")

    print("Отметь три точки:")
    print("1. Левая нижняя")
    print("2. Правая нижняя")
    print("3. Правая верхняя")

    points, = select_points(
        [cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)],
        ["Select points: 1, 2, 3"],
        3, 3
    )

    # Координаты трех опорных точек
    (x0, y0), (xr, yr), (xt, yt) = points

    # Ширина и высота в пикселях
    w_px = xr - x0
    h_px = yr - yt

    if w_px <= 0 or h_px <= 0:
        raise ValueError("Неверный порядок точек")

    # Физические размеры
    w_m = float(input("Ширина в метрах: ").replace(",", "."))
    h_m = float(input("Высота в метрах: ").replace(",", "."))

    if not (w_m > 0 and h_m > 0):
        raise ValueError("Некорректные размеры")

    config = {
        "x0": x0,
        "y0": y0,
        "w_px": w_px,
        "h_px": h_px,
        "w_m": w_m,
        "h_m": h_m,
        "rgb_size_wh": [rgb.shape[1], rgb.shape[0]]
    }

    (FOLDER / "coordinates.json").write_text(
        json.dumps(config, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print("Ширина в пикселях:", w_px)
    print("Высота в пикселях:", h_px)

    print("Коэффициент KX:", w_m / w_px)
    print("Коэффициент KY:", h_m / h_px)

    print("Разметка сохранена")


if __name__ == "__main__":
    main()