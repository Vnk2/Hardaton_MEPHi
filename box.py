
import cv2
import os

INPUT_DIR = "photos"
BOX_DIR = "cropped_boxes"

os.makedirs(BOX_DIR, exist_ok=True)

for filename in os.listdir(INPUT_DIR):

    if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    path = os.path.join(INPUT_DIR, filename)
    image = cv2.imread(path)

    if image is None:
        continue

    h, w = image.shape[:2]

    # Область ящика (для данного ракурса)
    x1 = int(w * 0.26)
    y1 = int(h * 0.12)
    x2 = int(w * 0.69)
    y2 = int(h * 0.67)

    # Вырезаем ящик
    box = image[y1:y2, x1:x2]

    name = os.path.splitext(filename)[0]

    cv2.imwrite(
        os.path.join(BOX_DIR, name + ".jpg"),
        box
    )

    print("Сохранён ящик:", name)

print("Первый этап завершён!")
