import argparse
from pathlib import Path
import shutil
import cv2
import numpy as np

from Termal_find_part.image_io import read_image
from Termal_find_part.transform import load_transform
from Termal_find_part.coordinates import load_coordinates
from Termal_find_part.pipeline import process_frame, save_result


FOLDER = Path(__file__).resolve().parent

RGB_FOLDER = Path(
    r'C:\Users\Honor\PycharmProjects\Full _variant_hardaton\color_file'
)

IR_FOLDER = Path(
    r'C:\Users\Honor\PycharmProjects\Full _variant_hardaton\thermal_photo'
)

OUTPUT_FOLDER = FOLDER / 'termal_analis_final'


def get_last_image(folder, prefix=''):
    if not folder.is_dir():
        raise FileNotFoundError(f'Папка не найдена: {folder}')

    files = []

    for path in folder.glob('*.png'):
        if not path.stem.startswith(prefix):
            continue

        number = path.stem[len(prefix):]

        if number.isdigit():
            files.append((int(number), path))

    if not files:
        raise FileNotFoundError(
            f'Изображения не найдены: {folder}'
        )

    return max(files, key=lambda x: x[0])


def check_geometry(rgb, ir):
    known = set()
    p = FOLDER / 'calibration_points.npz'

    if p.exists():
        with np.load(p, allow_pickle=False) as meta:
            for mode, image in [('ir', ir), ('rgb', rgb)]:
                key = mode + '_size_wh'

                if key in meta:
                    known.add(mode)

                    if list(meta[key]) != [
                        image.shape[1], image.shape[0]
                    ]:
                        raise ValueError(
                            f'Размер {mode} отличается '
                            'от сохранённой калибровки'
                        )

    for mode, image in [('ir', ir), ('rgb', rgb)]:
        path = FOLDER / f'{mode}_calibration.png'

        if path.exists():
            known.add(mode)
            ref = read_image(path, cv2.IMREAD_GRAYSCALE)

            if ref.shape != image.shape[:2]:
                raise ValueError(
                    f'Размер {mode} {image.shape[:2]} '
                    f'не совпадает с {path.name} {ref.shape}'
                )

    if len(known) < 2:
        print('ВНИМАНИЕ: калибровка проверена не полностью.')

    if rgb.shape[:2] == ir.shape and np.array_equal(
        cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), ir
    ):
        raise ValueError('RGB совпадает с ИК-кадром.')

    if (
        np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
        and np.array_equal(rgb[:, :, 1], rgb[:, :, 2])
    ):
        print('ВНИМАНИЕ: RGB-кадр монохромный.')


def create_output_folder():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    i = 1

    while True:
        output_dir = OUTPUT_FOLDER / f'ta_{i}'

        try:
            output_dir.mkdir(exist_ok=False)
            return output_dir

        except FileExistsError:
            i += 1


def save_without_timestamp(data, output_dir):
    save_result(data, output_dir)

    folders = [
        p for p in output_dir.iterdir()
        if p.is_dir() and (p / 'result.json').is_file()
    ]

    if len(folders) == 1:
        timestamp_dir = folders[0]

        for item in timestamp_dir.iterdir():
            shutil.move(
                str(item),
                str(output_dir / item.name)
            )

        timestamp_dir.rmdir()

    return output_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--show',
        action='store_true',
        help='Показать окна результатов'
    )

    args = parser.parse_args()

    # Получаем последние изображения
    rgb_number, rgb_path = get_last_image(
        RGB_FOLDER, prefix='col_'
    )

    ir_number, ir_path = get_last_image(IR_FOLDER)

    print('Последний RGB:', rgb_path)
    print('Последний IR:', ir_path)

    # Проверяем соответствие номеров кадров
    rgb_number, rgb_path = get_last_image(
        RGB_FOLDER, prefix='col_'
    )

    ir_number, ir_path = get_last_image(IR_FOLDER)

    print('Последний RGB:', rgb_path)
    print('Последний IR:', ir_path)

    rgb = read_image(rgb_path)
    ir = read_image(ir_path, cv2.IMREAD_GRAYSCALE)

    # Загружаем изображения
    rgb = read_image(rgb_path)
    ir = read_image(ir_path, cv2.IMREAD_GRAYSCALE)

    print('RGB (ширина, высота):', rgb.shape[1], rgb.shape[0])
    print('IR (ширина, высота):', ir.shape[1], ir.shape[0])

    check_geometry(rgb, ir)

    H = load_transform()

    print('H IR -> RGB:\n', H)

    metric = load_coordinates(rgb_shape=rgb.shape)

    if metric is None:
        print(
            'ВНИМАНИЕ: coordinates.json отсутствует. '
            'Координаты в метрах будут null.'
        )

    # Обработка последней пары
    data = process_frame(rgb, ir, H, metric)

    print('Горячих областей:', len(data['hotspots']))

    print(
        'Предполагаемых нагретых плат:',
        len(data['boards']) + len(data['rejected_boards'])
    )

    for b in data['boards']:
        print(
            f"Плата {b['board_id']}: "
            f"RGB центр {b['center_rgb_xy']}, "
            f"X={b['x_m']}, "
            f"Y={b['y_m']}, "
            f"{b['status']}"
        )

    for b in data['rejected_boards']:
        print(f"Плата {b['board_id']}: {b['reason']}")

        if 'contour_rgb' in b:
            q = np.asarray(b['contour_rgb'])
            print('RGB min/max:', q.min(axis=0), q.max(axis=0))

    # Сохранение результатов
    output_dir = create_output_folder()
    output = save_without_timestamp(data, output_dir)

    print('Сохранено фотографий плат:', len(data['boards']))
    print('Результаты:', output)
    return (len(data['boards']) + len(data['rejected_boards']))

if __name__ == '__main__':
    main()