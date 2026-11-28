from datetime import datetime
from pathlib import Path
import time
import cv2
from pygrabber.dshow_graph import FilterGraph

DATASET_DIR = Path("dataset/thermal")


def make_sample_name(index: int, prefix: str = "thermal") -> str:
    now = datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S") + f"_{now.microsecond // 1000:03d}"
    return f"{index:06d}_{prefix}_{ts}.png"


def next_start_index(folder: Path) -> int:
    existing = sorted(folder.glob("*.png"))
    if not existing:
        return 1
    nums = []
    for p in existing:
        head = p.stem.split("_", 1)[0]
        if head.isdigit():
            nums.append(int(head))
    return (max(nums) + 1) if nums else len(existing) + 1


def find_av_to_usb_index(target_name: str = "av to usb2.0") -> int:
    """Возвращает индекс DirectShow для устройства AV TO USB2.0."""
    devices = FilterGraph().get_input_devices()
    print("Список камер в системе:")
    for i, name in enumerate(devices):
        print(f"  [{i}] {name}")

    for idx, name in enumerate(devices):
        low = name.lower()
        if target_name in low and "honor" not in low:
            return idx

    raise RuntimeError(f"Устройство '{target_name}' не найдено в списке камер.")


def open_thermal(explicit_index: int | None = None) -> tuple[int, cv2.VideoCapture]:
    """Открывает тепловизор (AV TO USB2.0) в разрешении 640x480."""
    idx = explicit_index if explicit_index is not None else find_av_to_usb_index()
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть устройство по индексу {idx}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    time.sleep(0.3)

    # Пропускаем первые кадры для стабилизации аналогового захвата PAL B
    for _ in range(5):
        cap.read()

    return idx, cap


def save_thermal_photo(
    output_dir: Path = DATASET_DIR,
    explicit_index: int | None = None,
) -> Path:
    """Сохраняет один кадр с тепловизора в папку датасета."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shot_id = next_start_index(output_dir)

    idx, cap = open_thermal(explicit_index)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError("Устройство открыто, но кадр не получен.")

    out_path = output_dir / make_sample_name(shot_id)
    cv2.imwrite(str(out_path), frame)
    print(f"Готово: кадр сохранён в {out_path} (индекс={idx}, shape={frame.shape})")
    return out_path


def show_thermal_preview(
    output_dir: Path = DATASET_DIR,
    explicit_index: int | None = None,
    auto_interval_sec: float = 0.5,
) -> None:
    """Живой просмотр с тепловизора ('s' — фото, 'a' — автосбор, 'q' — выход)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shot_id = next_start_index(output_dir)
    auto_save = False
    last_auto = 0.0

    idx, cap = open_thermal(explicit_index)
    print("Клавиши: [s] — сохранить кадр, [a] — автосбор вкл/выкл, [q] — выход")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Поток прервался.")
            break

        now = time.monotonic()
        if auto_save and (now - last_auto) >= auto_interval_sec:
            out_path = output_dir / make_sample_name(shot_id)
            cv2.imwrite(str(out_path), frame)
            print(f"[AUTO] Сохранён снимок: {out_path}")
            shot_id += 1
            last_auto = now

        cv2.imshow(f"AV TO USB2.0 [idx={idx}]", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            out_path = output_dir / make_sample_name(shot_id)
            cv2.imwrite(str(out_path), frame)
            print(f"Сохранён снимок: {out_path}")
            shot_id += 1
        elif key == ord("a"):
            auto_save = not auto_save
            last_auto = now
            print(f"Автосбор: {'ВКЛ' if auto_save else 'ВЫКЛ'}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    save_thermal_photo()
    # show_thermal_preview()