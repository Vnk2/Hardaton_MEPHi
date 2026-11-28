
import cv2
import numpy as np
import os

INPUT_DIR = "photos"
OUTPUT_DIR = "boards"
DEBUG_DIR = "debug"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DEBUG_DIR, exist_ok=True)


def find_boards(image, filename):

    height, width = image.shape[:2]

    # Переводим изображение в HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Ищем цветные области
    mask = cv2.inRange(
        hsv,
        np.array([0, 45, 20]),
        np.array([180, 255, 255])
    )

    # Ограничиваем область поиска столом,
    # где на примере расположены платы
    roi = np.zeros((height, width), dtype=np.uint8)

    roi[int(height * 0.63):, int(width * 0.68):] = 255

    mask = cv2.bitwise_and(mask, roi)

    # Объединяем близкие области
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (7, 7)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    mask = cv2.dilate(mask, kernel, iterations=1)

    # Ищем контуры
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    debug = image.copy()

    board_number = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        # Убираем слишком маленькие объекты
        if area < 1000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Проверяем размеры области
        if w < 20 or h < 15:
            continue

        if w * h > width * height * 0.15:
            continue

        # Добавляем отступ вокруг платы
        padding = 20

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)

        x2 = min(width, x + w + padding)
        y2 = min(height, y + h + padding)

        # Вырезаем плату
        board = image[y1:y2, x1:x2]

        board_number += 1

        # Сохраняем плату
        output_path = os.path.join(
            OUTPUT_DIR,
            f"{filename}_board_{board_number}.jpg"
        )

        cv2.imwrite(output_path, board)

        # Отмечаем найденную область
        cv2.rectangle(
            debug,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        print(f"Найдена плата: {output_path}")

    # Сохраняем изображение для проверки
    cv2.imwrite(
        os.path.join(DEBUG_DIR, filename + ".jpg"),
        debug
    )

    print(f"{filename}: найдено объектов: {board_number}")


# Обрабатываем все фотографии
for filename in os.listdir(INPUT_DIR):

    if filename.lower().endswith((".jpg", ".jpeg", ".png")):

        path = os.path.join(INPUT_DIR, filename)

        image = cv2.imread(path)

        if image is None:
            continue

        name = os.path.splitext(filename)[0]

        find_boards(image, name)
