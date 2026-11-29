from pathlib import Path
import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f'Не удалось прочитать {path}')
    return image


def write_image(path, image):
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f'Не удалось записать {path}')
    path.write_bytes(buf.tobytes())
