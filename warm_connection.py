
import time
import cv2
from pygrabber.dshow_graph import FilterGraph
from pathlib import Path


def find_av_to_usb_index() -> int:
    """Автоматический поиск тепловизора."""
    devices = FilterGraph().get_input_devices()

    for idx, name in enumerate(devices):
        if "av to usb2.0" in name.lower():

            return idx

    raise RuntimeError("Тепловизор AV TO USB2.0 не найден.")


def open_thermal():
    """Подключение к тепловизору."""
    idx = find_av_to_usb_index()
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Не удалось открыть тепловизор.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    time.sleep(1)

    return cap


def save_thermal_photo():
    """Сохранение фотографии тепловизора."""
    output_dir = Path(__file__).resolve().parent / "thermal_photo"
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = [
        int(p.stem)
        for p in output_dir.glob("*.png")
        if p.stem.isdigit()
    ]

    shot_id = max(existing, default=0) + 1

    cap = open_thermal()
    frame = None

    try:
        for _ in range(30):
            ret, image = cap.read()

            if ret and image is not None:
                frame = image
            else:
                time.sleep(0.1)
    finally:
        cap.release()

    if frame is None:
        raise RuntimeError("Не удалось получить кадр.")

    output_path = output_dir / f"{shot_id}.png"

    if not cv2.imwrite(str(output_path), frame):
        raise RuntimeError("Не удалось сохранить фотографию.")



if __name__ == "__main__":
    save_thermal_photo()
