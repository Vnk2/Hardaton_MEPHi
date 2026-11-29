from pathlib import Path
import cv2
import numpy as np

from Termal_find_part.image_io import read_image, write_image
from Termal_find_part.transform import load_transform


FOLDER = Path(__file__).resolve().parent

# Пути к папкам
BASE_DIR = Path(
    r"C:\Users\Honor\PycharmProjects\Full _variant_hardaton"
)

RGB_DIR = BASE_DIR / "color_file"
IR_DIR = BASE_DIR / "thermal_photo"

OUTPUT_DIR = BASE_DIR / "sait" / "shared_folder"

# Размеры калибровочных кадров
RGB_CAL_SIZE = (4024, 3036)
IR_CAL_SIZE = (640, 480)


def get_latest_photo(directory):
    """Возвращает последнюю сохранённую фотографию."""

    photos = list(directory.glob("*.png"))

    if not photos:
        raise FileNotFoundError(
            f"Нет фотографий в папке {directory}"
        )

    return max(photos, key=lambda p: p.stat().st_mtime)


def calibration_sizes():
    """Возвращает размеры калибровочных кадров."""

    rgb_size, ir_size = RGB_CAL_SIZE, IR_CAL_SIZE

    meta_path = FOLDER / "calibration_points.npz"

    if meta_path.exists():
        with np.load(meta_path, allow_pickle=False) as meta:
            if "rgb_size_wh" in meta:
                rgb_size = tuple(map(int, meta["rgb_size_wh"]))

            if "ir_size_wh" in meta:
                ir_size = tuple(map(int, meta["ir_size_wh"]))

    return rgb_size, ir_size


def make_multiframe(rgb, ir, H, rgb_cal_size, ir_cal_size):
    """Переносит RGB в координаты ИК."""

    h_rgb, w_rgb = rgb.shape[:2]
    h_ir, w_ir = ir.shape[:2]

    w_cal, h_cal = rgb_cal_size

    if (w_ir, h_ir) != tuple(ir_cal_size):
        raise ValueError(
            "Размер ИК не совпадает с калибровочным"
        )

    if min(w_cal, h_cal) <= 0:
        raise ValueError(
            "Некорректные размеры калибровки RGB"
        )

    # Поправка на изменение разрешения RGB
    S = np.diag([
        w_rgb / w_cal,
        h_rgb / h_cal,
        1.0
    ])

    H_ir_to_rgb = S @ H

    # Обратная гомография RGB -> IR
    H_rgb_to_ir = np.linalg.inv(H_ir_to_rgb)

    # Совмещение изображений
    rgb_aligned = cv2.warpPerspective(
        rgb,
        H_rgb_to_ir,
        (w_ir, h_ir),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return rgb_aligned, ir.copy()


def main():

    # Получаем последние фотографии
    rgb_path = get_latest_photo(RGB_DIR)
    ir_path = get_latest_photo(IR_DIR)

    # print(f"Цветная фотография: {rgb_path.name}")
    # print(f"Термальная фотография: {ir_path.name}")

    # Загружаем изображения
    rgb = read_image(rgb_path)
    ir = read_image(ir_path, cv2.IMREAD_UNCHANGED)

    # Загружаем калибровку
    H = load_transform()

    rgb_cal_size, ir_cal_size = calibration_sizes()

    # Совмещаем изображения
    rgb_aligned, ir_original = make_multiframe(
        rgb,
        ir,
        H,
        rgb_cal_size,
        ir_cal_size
    )

    # Создаём папку сохранения
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Сохраняем изображения для сайта
    write_image(
        OUTPUT_DIR / "vis_marked.png",
        rgb_aligned
    )

    write_image(
        OUTPUT_DIR / "ir_aligned.png",
        ir_original
    )

    # print("Размер мультикадра:", ir.shape[1], "x", ir.shape[0])
    # print("Результаты сохранены:", OUTPUT_DIR)

