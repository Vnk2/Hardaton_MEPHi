import cv2
import numpy as np
from pathlib import Path
from datetime import datetime

from hotspots import find_hotspots
from contours import find_heated_boards
from transform import load_transform, transform_hotspots
from crop import crop_board

FOLDER = Path(__file__).resolve().parent
PADDING = 30  # RGB pixels; increase if calibration error is larger


def main():
    rgb = cv2.imread(str(FOLDER / "rgb.png"))
    ir = cv2.imread(str(FOLDER / "ir.png"), cv2.IMREAD_GRAYSCALE)
    if rgb is None or ir is None:
        raise ValueError("Не удалось загрузить ir.png или rgb.png")

    # Check the resolution against the calibration images, if available.
    for name, image in [("ir_calibration.png", ir), ("rgb_calibration.png", rgb)]:
        path = FOLDER / name
        if path.exists():
            reference = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if reference is None or reference.shape != image.shape[:2]:
                raise ValueError(f"Размер текущего кадра не совпадает с {name}")

    hotspots_ir, mask = find_hotspots(ir)
    H = load_transform()
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("Некорректная матрица гомографии")

    boards_ir, edges = find_heated_boards(ir, hotspots_ir)
    hotspots_rgb = transform_hotspots(hotspots_ir, H)
    print("Горячих областей:", len(hotspots_ir))
    print("Предполагаемых нагретых плат:", len(boards_ir))

    ir_display = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    result = rgb.copy()
    h_rgb, w_rgb = rgb.shape[:2]
    output = FOLDER / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)

    # A heat point outside all candidate boards is not classified as a board.
    for p_ir, p_rgb in zip(hotspots_ir, hotspots_rgb):
        inside = any(cv2.pointPolygonTest(c, tuple(map(float, p_ir)), False) >= 0
                     for c in boards_ir)
        color = (0, 0, 255) if inside else (0, 165, 255)
        cv2.drawMarker(ir_display, tuple(np.rint(p_ir).astype(int)), color,
                       cv2.MARKER_CROSS, 8, 1)
        if np.isfinite(p_rgb).all() and 0 <= p_rgb[0] < w_rgb and 0 <= p_rgb[1] < h_rgb:
            cv2.drawMarker(result, tuple(np.rint(p_rgb).astype(int)), color,
                           cv2.MARKER_CROSS, 16, 2)
        if not inside:
            distances = [
                cv2.pointPolygonTest(c, tuple(map(float, p_ir)), True)
                for c in boards_ir
            ]
            print(
                "Горячая точка IR", p_ir,
                "проекция RGB", p_rgb,
                "найдено контуров", len(boards_ir),
                "расстояние до ближайшего контура, px", max(distances, default=None),
                flush=True,
            )

    saved = 0
    for i, contour_ir in enumerate(boards_ir, start=1):
        cv2.polylines(ir_display, [np.rint(contour_ir).astype(np.int32)],
                      True, (0, 255, 0), 1)
        contour_rgb = transform_hotspots(contour_ir.reshape(-1, 2), H)
        if not np.isfinite(contour_rgb).all():
            print(f"Плата {i}: некорректное преобразование")
            continue
        # Reject partially visible boards rather than sending incomplete crops.
        if not (np.all(contour_rgb[:, 0] >= 0) and np.all(contour_rgb[:, 0] < w_rgb)
                and np.all(contour_rgb[:, 1] >= 0) and np.all(contour_rgb[:, 1] < h_rgb)):
            print(f"Плата {i}: контур выходит за границы RGB")
            continue
        board = crop_board(rgb, contour_rgb, padding=PADDING)
        if board is None:
            continue
        path = output / f"board_{i}.png"
        if not cv2.imwrite(str(path), board):
            raise OSError(f"Не удалось сохранить {path}")
        saved += 1
        polygon = np.rint(contour_rgb).astype(np.int32)
        cv2.polylines(result, [polygon], True, (0, 255, 0), 2)
        x, y, w, h = cv2.boundingRect(polygon)
        cv2.putText(result, f"Board {i}", (x, max(15, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        print(f"Плата {i}: сохранена {board.shape[1]}x{board.shape[0]} px")

    for name, image in [("mask.png", mask), ("edges.png", edges),
                        ("ir_detected.png", ir_display), ("result.png", result)]:
        if not cv2.imwrite(str(output / name), image):
            raise OSError(f"Не удалось сохранить {name}")

    print("Сохранено фотографий плат:", saved)
    print("Результаты:", output)
    for name, image in [("RGB", result), ("IR", ir_display)]:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
