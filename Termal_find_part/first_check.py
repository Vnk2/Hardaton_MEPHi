import cv2
from pathlib import Path
from Termal_find_part.image_io import read_image

FOLDER = Path(
    r'/thermal_photo'
)


def check_overheating(ir, threshold=220, min_area=10):
    _, mask = cv2.threshold(
        ir, threshold, 255, cv2.THRESH_BINARY
    )

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            return 1

    return 0


def main():
    photos = sorted(FOLDER.glob('*.png'))


    if not photos:
        raise FileNotFoundError('Фотографии не найдены')

    for photo in photos:
        ir = read_image(photo, cv2.IMREAD_GRAYSCALE)

        if check_overheating(ir) == 1:
            return 1

    return 0


if __name__ == '__main__':
    raise SystemExit(main())