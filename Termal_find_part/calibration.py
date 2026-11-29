from pathlib import Path
import cv2
import numpy as np
from image_io import read_image
from ui_points import select_points
from transform import transform_hotspots

FOLDER = Path(__file__).resolve().parent


def main():
    ir = read_image(FOLDER / 'ir_calibration.png')
    rgb = read_image(FOLDER / 'rgb_calibration.png')
    print('Отмечай по очереди IR -> RGB. Первые 10+ пар для H, последние 5 для проверки.')
    a, b = select_points([cv2.cvtColor(ir, cv2.COLOR_BGR2RGB),
                          cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)], ['IR', 'RGB'], 15)
    a, b = np.float32(a), np.float32(b)
    H, mask = cv2.findHomography(a[:-5], b[:-5], cv2.RANSAC, 3.0)
    if H is None or mask is None or mask.sum() < 4 or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Не удалось вычислить гомографию')
    errors = np.linalg.norm(transform_hotspots(a[-5:], H)-b[-5:], axis=1)
    if not np.isfinite(errors).all():
        raise ValueError('Некорректная проекция контрольных точек')
    print('Матрица:\n', H)
    print('Принято:', int(mask.sum()), 'из', len(a)-5)
    print('Контрольные ошибки, px:', errors)
    print('Средняя:', errors.mean(), 'максимальная:', errors.max())
    if input('Сохранить эту матрицу? [y/N]: ').strip().lower() not in ('y','yes','д','да'):
        raise SystemExit('Старая матрица не изменена')
    np.save(FOLDER / 'calibration.npy', H)
    np.savez(FOLDER / 'calibration_points.npz', points_ir=a, points_rgb=b,
             ir_size_wh=[ir.shape[1],ir.shape[0]], rgb_size_wh=[rgb.shape[1],rgb.shape[0]],
             test_errors_px=errors)
    print('Калибровка сохранена')


if __name__ == '__main__':
    main()
