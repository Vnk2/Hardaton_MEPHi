
import cv2
import numpy as np
import os

# ==========================================
# НАСТРОЙКИ
# ==========================================

INPUT_ROOT = "photos"
OUTPUT_ROOT = "processed"

# Координаты обрезки шкафа
# Относительно исходной фотографии
BOX_X1 = 0.26
BOX_Y1 = 0.12
BOX_X2 = 0.69
BOX_Y2 = 0.67

# Отступы вокруг найденной платы
TIGHT_PADDING = 0.06
WIDE_PADDING = 0.25

# Расширение фотографий
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# ==========================================
# ПОИСК ПЛАТЫ
# ==========================================

def find_board(image):

    h, w = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ищем тёмные области
    _, mask = cv2.threshold(
        gray,
        105,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Убираем шум
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_box = None
    best_score = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < h * w * 0.0005:
            continue

        x, y, bw, bh = cv2.boundingRect(contour)

        ratio = bw / bh

        if ratio < 0.35 or ratio > 2.8:
            continue

        rectangularity = area / (bw * bh)

        if rectangularity < 0.35:
            continue

        if bw * bh > h * w * 0.25:
            continue

        score = area * rectangularity

        if score > best_score:

            best_score = score
            best_box = (x, y, bw, bh)

    return best_box


# ==========================================
# ОБРАБОТКА ОДНОЙ ФОТОГРАФИИ
# ==========================================

def process_image(image, filename, folders):

    h, w = image.shape[:2]

    # --------------------------------------
    # ЭТАП 1. ОБРЕЗКА ШКАФА
    # --------------------------------------

    x1 = int(w * BOX_X1)
    y1 = int(h * BOX_Y1)

    x2 = int(w * BOX_X2)
    y2 = int(h * BOX_Y2)

    box = image[y1:y2, x1:x2]

    # Сохраняем обрезанный шкаф
    cv2.imwrite(
        os.path.join(folders["box"], filename + ".jpg"),
        box
    )

    # --------------------------------------
    # ЭТАП 2. ПОИСК ПЛАТЫ В ШКАФУ
    # --------------------------------------

    result = find_board(box)

    if result is None:

        print("Плата не найдена:", filename)

        cv2.imwrite(
            os.path.join(
                folders["not_found"],
                filename + ".jpg"
            ),
            box
        )

        return False

    x, y, bw, bh = result

    box_h, box_w = box.shape[:2]

    # --------------------------------------
    # ЭТАП 3. ОБЫЧНАЯ ОБРЕЗКА
    # --------------------------------------

    pad_x = int(bw * TIGHT_PADDING)
    pad_y = int(bh * TIGHT_PADDING)

    tx1 = max(0, x - pad_x)
    ty1 = max(0, y - pad_y)

    tx2 = min(box_w, x + bw + pad_x)
    ty2 = min(box_h, y + bh + pad_y)

    board_tight = box[ty1:ty2, tx1:tx2]

    # --------------------------------------
    # ЭТАП 4. РАСШИРЕННАЯ ОБРЕЗКА
    # --------------------------------------

    wide_pad_x = int(bw * WIDE_PADDING)
    wide_pad_y = int(bh * WIDE_PADDING)

    wx1 = max(0, x - wide_pad_x)
    wy1 = max(0, y - wide_pad_y)

    wx2 = min(box_w, x + bw + wide_pad_x)
    wy2 = min(box_h, y + bh + wide_pad_y)

    board_wide = box[wy1:wy2, wx1:wx2]

    # --------------------------------------
    # ЭТАП 5. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
    # --------------------------------------

    cv2.imwrite(
        os.path.join(
            folders["boards"],
            filename + "_board.jpg"
        ),
        board_tight,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    cv2.imwrite(
        os.path.join(
            folders["boards_wide"],
            filename + "_wide.jpg"
        ),
        board_wide,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    # --------------------------------------
    # ЭТАП 6. ПРОВЕРОЧНОЕ ИЗОБРАЖЕНИЕ
    # --------------------------------------

    debug = box.copy()

    # Зелёный - обычная обрезка
    cv2.rectangle(
        debug,
        (tx1, ty1),
        (tx2, ty2),
        (0, 255, 0),
        2
    )

    # Синий - расширенная обрезка
    cv2.rectangle(
        debug,
        (wx1, wy1),
        (wx2, wy2),
        (255, 0, 0),
        2
    )

    cv2.imwrite(
        os.path.join(
            folders["debug"],
            filename + "_debug.jpg"
        ),
        debug
    )

    print("Успешно обработано:", filename)

    return True


# ==========================================
# ОБРАБОТКА ОДНОЙ ПАПКИ
# ==========================================

def process_folder(folder_path, folder_name):

    print("\n================================")
    print("ОБРАБОТКА ПАПКИ:", folder_name)
    print("================================")

    # Создаём отдельную папку для каждой группы
    output_path = os.path.join(
        OUTPUT_ROOT,
        folder_name
    )

    folders = {

        "box": os.path.join(output_path, "box"),

        "boards": os.path.join(output_path, "boards"),

        "boards_wide": os.path.join(output_path, "boards_wide"),

        "debug": os.path.join(output_path, "debug"),

        "not_found": os.path.join(output_path, "not_found")
    }

    # Создаём все папки
    for path in folders.values():
        os.makedirs(path, exist_ok=True)

    success = 0
    failed = 0

    # Перебираем фотографии
    for filename in os.listdir(folder_path):

        if not filename.lower().endswith(IMAGE_EXTENSIONS):
            continue

        path = os.path.join(folder_path, filename)

        image = cv2.imread(path)

        if image is None:
            print("Ошибка чтения:", filename)
            failed += 1
            continue

        name = os.path.splitext(filename)[0]

        if process_image(image, name, folders):
            success += 1
        else:
            failed += 1

    print("\nРезультаты:", folder_name)
    print("Успешно:", success)
    print("Не найдено:", failed)

    return success, failed


# ==========================================
# ГЛАВНАЯ ФУНКЦИЯ
# ==========================================

def main():

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    success_total = 0
    failed_total = 0

    # Получаем все папки внутри photoes
    folders = [
        name for name in os.listdir(INPUT_ROOT)
        if os.path.isdir(os.path.join(INPUT_ROOT, name))
    ]

    print("Найдено папок:", len(folders))

    # Обрабатываем каждую папку
    for folder_name in sorted(folders):

        folder_path = os.path.join(
            INPUT_ROOT,
            folder_name
        )

        success, failed = process_folder(
            folder_path,
            folder_name
        )

        success_total += success
        failed_total += failed

    # Общая статистика
    print("\n================================")
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print("================================")

    print("Всего папок:", len(folders))
    print("Успешно обработано:", success_total)
    print("Не найдено:", failed_total)


if __name__ == "__main__":
    main()
