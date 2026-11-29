
from datetime import datetime
from pathlib import Path
import time
import cv2
from pygrabber.dshow_graph import FilterGraph


# ==========================================
# НАСТРОЙКИ
# ==========================================

DATASET_DIR = Path("dataset/thermal")

# Интервал сохранения фотографий в секундах
AUTO_INTERVAL_SEC = 1.0

# Разрешение камеры
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ==========================================
# СОЗДАНИЕ ИМЕНИ ФАЙЛА
# ==========================================

def make_sample_name(index: int, prefix: str = "thermal") -> str:
    now = datetime.now()

    ts = now.strftime("%Y%m%d_%H%M%S")
    ts += f"_{now.microsecond // 1000:03d}"

    return f"{index:06d}_{prefix}_{ts}.png"


# ==========================================
# ПОИСК СЛЕДУЮЩЕГО НОМЕРА
# ==========================================

def next_start_index(folder: Path) -> int:
    existing = list(folder.glob("*.png"))

    if not existing:
        return 1

    nums = []

    for p in existing:
        head = p.stem.split("_", 1)[0]

        if head.isdigit():
            nums.append(int(head))

    return max(nums) + 1 if nums else len(existing) + 1


# ==========================================
# ПОИСК ТЕПЛОВИЗОРА
# ==========================================

def find_av_to_usb_index(target_name: str = "av to usb2.0") -> int:
    """Возвращает индекс DirectShow для устройства AV TO USB2.0."""

    devices = FilterGraph().get_input_devices()

    print("Список камер в системе:")

    for i, name in enumerate(devices):
        print(f"  [{i}] {name}")

    for idx, name in enumerate(devices):
        low = name.lower()

        if target_name in low and "honor" not in low:
            print(f"\nНайден тепловизор: {name}")
            return idx

    raise RuntimeError(
        f"Устройство '{target_name}' не найдено в списке камер."
    )


# ==========================================
# ПОДКЛЮЧЕНИЕ К ТЕПЛОВИЗОРУ
# ==========================================

def open_thermal(
    explicit_index: int | None = None
) -> tuple[int, cv2.VideoCapture]:

    idx = (
        explicit_index
        if explicit_index is not None
        else find_av_to_usb_index()
    )

    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

    if not cap.isOpened():
        raise RuntimeError(
            f"Не удалось открыть устройство по индексу {idx}"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    time.sleep(0.3)

    # Пропускаем первые кадры для стабилизации захвата
    for _ in range(5):
        cap.read()

    return idx, cap


# ==========================================
# ПОСТОЯННЫЙ СБОР ФОТОГРАФИЙ
# ==========================================

def show_thermal_preview(
    output_dir: Path = DATASET_DIR,
    explicit_index: int | None = None,
    auto_interval_sec: float = AUTO_INTERVAL_SEC,
) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)

    shot_id = next_start_index(output_dir)

    idx, cap = open_thermal(explicit_index)

    print("\n===================================")
    print("   ЗАПУЩЕН ПОСТОЯННЫЙ СБОР")
    print("===================================")
    print(f"Камера: AV TO USB2.0")
    print(f"Индекс камеры: {idx}")
    print(f"Интервал: {auto_interval_sec} сек.")
    print(f"Папка сохранения: {output_dir.resolve()}")
    print("Нажми Q для остановки.")
    print("===================================\n")

    last_save = time.monotonic()

    try:
        while True:

            # Получаем кадр с тепловизора
            ret, frame = cap.read()

            if not ret or frame is None:
                print("Поток прервался.")
                break

            now = time.monotonic()

            # Проверяем, прошла ли одна секунда
            if now - last_save >= auto_interval_sec:

                out_path = output_dir / make_sample_name(shot_id)

                # Сохраняем фотографию
                success = cv2.imwrite(str(out_path), frame)

                if success:
                    print(f"[{shot_id:06d}] Сохранено: {out_path}")
                    shot_id += 1
                else:
                    print("Ошибка сохранения фотографии!")

                last_save = now

            # Показываем изображение в реальном времени
            cv2.imshow(
                f"AV TO USB2.0 [idx={idx}]",
                frame
            )

            # Проверяем нажатие клавиши
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nОстановка сбора...")
                break

    except KeyboardInterrupt:
        print("\nСбор остановлен пользователем.")

    finally:
        # Освобождаем камеру
        cap.release()

        # Закрываем окна OpenCV
        cv2.destroyAllWindows()

        print("\n===================================")
        print("СБОР ФОТОГРАФИЙ ЗАВЕРШЁН")
        print(f"Следующий номер: {shot_id}")
        print("===================================")


# ==========================================
# ЗАПУСК ПРОГРАММЫ
# ==========================================

if __name__ == "__main__":
    show_thermal_preview(
        auto_interval_sec=1.0
    )
