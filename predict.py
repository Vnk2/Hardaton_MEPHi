
import sys
import json
import torch
import torch.nn as nn

from PIL import Image
from torchvision import models, transforms


MODEL_FILE = "board_classifier.pth"
CLASSES_FILE = "classes.json"

IMAGE_SIZE = 224


def predict(image_path):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Загружаем названия классов
    with open(CLASSES_FILE, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    # Создаём такую же архитектуру
    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    # Загружаем обученные веса
    state = torch.load(
        MODEL_FILE,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state)

    model = model.to(device)
    model.eval()

    # Подготовка фотографии
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    # Предсказание
    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        top_values, top_indices = torch.topk(
            probabilities,
            min(3, len(class_names)),
            dim=1
        )

    print("\nРЕЗУЛЬТАТ РАСПОЗНАВАНИЯ")

    for value, index in zip(
        top_values[0],
        top_indices[0]
    ):

        print(
            f"{class_names[index.item()]}: "
            f"{value.item() * 100:.2f}%"
        )


if __name__ == "__main__":

    image_path = "img_4.png"

    predict(image_path)

