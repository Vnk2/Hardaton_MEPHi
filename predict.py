
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = "best.pt"
IMAGE_PATH = "img.png"

if not Path(MODEL_PATH).exists():
    raise FileNotFoundError(MODEL_PATH)

if not Path(IMAGE_PATH).exists():
    raise FileNotFoundError(IMAGE_PATH)

model = YOLO(MODEL_PATH)

print("\nКлассы модели:")
print(model.names)

results = model.predict(
    source=IMAGE_PATH,
    imgsz=512,
    verbose=False
)

for result in results:

    probabilities = result.probs

    print("\nРЕЗУЛЬТАТЫ:")
    print("-------------------------")

    # Вероятности всех шести классов
    for index, probability in enumerate(
        probabilities.data.tolist()
    ):
        class_name = result.names[index]

        print(
            f"Плата {class_name}: "
            f"{probability * 100:.2f}%"
        )

    print("-------------------------")

    best_index = probabilities.top1
    if(probabilities.top1conf < 60):
        print("Итог: греется не плата")
    else:
        print("ИТОГ:", result.names[best_index])
        print(
            "Уверенность:",
            f"{float(probabilities.top1conf):.2%}"
        )
