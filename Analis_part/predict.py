from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "C:\\Users\\Honor\\PycharmProjects\\Full _variant_hardaton\\Analis_part\\best.pt"
IMAGE_SIZE = 512
CONFIDENCE_THRESHOLD = 0.80

# 1. Загрузка модели (только один раз!)

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(MODEL_PATH)

model = YOLO(MODEL_PATH)

# print("Модель успешно загружена!")
# print("Классы модели:", model.names)


# =====================================
# 2. Функция распознавания изображения
# =====================================

def predict(image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    results = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        verbose=False,
        save=False
    )

    result = results[0]
    probabilities = result.probs

    # print("\nРЕЗУЛЬТАТЫ:")
    # print("-------------------------")

    # Вероятности всех шести классов
    for index, probability in enumerate(
        probabilities.data.tolist()
    ):
        class_name = result.names[index]

    #     print(
    #         f"Плата {class_name}: "
    #         f"{probability * 100:.2f}%"
    #     )
    #
    # print("-------------------------")

    best_index = probabilities.top1
    confidence = float(probabilities.top1conf)

    if confidence < CONFIDENCE_THRESHOLD:
        # print("Итог: греется не плата")
        detected_class = 0
    else:
        detected_class = result.names[best_index]
        #
        # print("ИТОГ:", detected_class)
        # print(f"Уверенность: {confidence:.2%}")

    # Возвращаем результат, чтобы его можно было использовать
    return {
        "class": detected_class,
        "confidence": confidence,
        "probabilities": probabilities.data.tolist()
    }
#
# print(predict("C:\\Users\\Honor\\PycharmProjects\\Full _variant_hardaton\\Termal_find_part\\termal_analis_final\\ta_54\\boards\\board_001.png"))
#
#
# # =====================================
# использование
# =====================================



