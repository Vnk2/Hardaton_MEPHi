
import os
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from torchvision import models, transforms


# =====================================
# НАСТРОЙКИ
# =====================================

DATA_DIR = Path("processed")
MODEL_FILE = "board_classifier.pth"
CLASSES_FILE = "classes.json"

EPOCHS = 15
BATCH_SIZE = 16
LEARNING_RATE = 0.0001

IMAGE_SIZE = 224
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)


# =====================================
# СОБИРАЕМ ИЗОБРАЖЕНИЯ
# =====================================

def load_data():

    class_names = []
    train_samples = []
    val_samples = []

    for folder in sorted(DATA_DIR.iterdir()):

        boards_dir = folder / "boards"

        if not folder.is_dir() or not boards_dir.exists():
            continue

        images = [
            p for p in boards_dir.iterdir()
            if p.suffix.lower() in
            (".jpg", ".jpeg", ".png", ".bmp")
        ]

        if len(images) < 2:
            print("Недостаточно фотографий:", folder.name)
            continue

        class_id = len(class_names)
        class_names.append(folder.name)

        random.shuffle(images)

        # 20% изображений для проверки
        val_count = max(1, int(len(images) * 0.2))

        val_samples.extend(
            [(p, class_id) for p in images[:val_count]]
        )

        train_samples.extend(
            [(p, class_id) for p in images[val_count:]]
        )

        print(
            f"{folder.name}: "
            f"всего {len(images)}, "
            f"обучение {len(images) - val_count}, "
            f"проверка {val_count}"
        )

    if len(class_names) < 2:
        raise ValueError(
            "Нужно минимум два класса с фотографиями в папках boards"
        )

    return class_names, train_samples, val_samples


# =====================================
# DATASET
# =====================================

class BoardDataset(Dataset):

    def __init__(self, samples, transform):

        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        path, label = self.samples[index]

        image = Image.open(path).convert("RGB")

        image = self.transform(image)

        return image, label


# =====================================
# ОБУЧЕНИЕ
# =====================================

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nУстройство:", device)

    class_names, train_samples, val_samples = load_data()

    print("\nКлассы:", class_names)

    # Преобразования изображений
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    train_dataset = BoardDataset(
        train_samples, train_transform
    )

    val_dataset = BoardDataset(
        val_samples, val_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Загружаем предварительно обученную ResNet18
    weights = models.ResNet18_Weights.DEFAULT

    model = models.resnet18(weights=weights)

    # Меняем последний слой на количество наших классов
    model.fc = nn.Linear(
        model.fc.in_features,
        len(class_names)
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_accuracy = 0.0
    best_state = None

    # =================================
    # ЦИКЛ ОБУЧЕНИЯ
    # =================================

    for epoch in range(EPOCHS):

        print(f"\nЭпоха {epoch + 1}/{EPOCHS}")

        for phase, loader in [
            ("train", train_loader),
            ("val", val_loader)
        ]:

            model.train(phase == "train")

            total_loss = 0.0
            correct = 0
            total = 0

            for images, labels in loader:

                images = images.to(device)
                labels = labels.to(device)

                if phase == "train":
                    optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):

                    outputs = model(images)

                    loss = criterion(outputs, labels)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                total_loss += loss.item() * images.size(0)

                predictions = outputs.argmax(dim=1)

                correct += (predictions == labels).sum().item()
                total += labels.size(0)

            accuracy = correct / total
            avg_loss = total_loss / total

            print(
                f"{phase}: "
                f"loss={avg_loss:.4f}, "
                f"accuracy={accuracy:.2%}"
            )

            # Сохраняем лучшую модель
            if phase == "val" and accuracy > best_accuracy:

                best_accuracy = accuracy

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    # =================================
    # СОХРАНЕНИЕ МОДЕЛИ
    # =================================

    if best_state is None:
        raise RuntimeError("Не удалось получить модель")

    model.load_state_dict(best_state)

    torch.save(model.state_dict(), MODEL_FILE)

    with open(CLASSES_FILE, "w", encoding="utf-8") as file:
        json.dump(
            class_names,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nОбучение завершено!")
    print("Лучшая точность:", f"{best_accuracy:.2%}")
    print("Модель сохранена:", MODEL_FILE)
    print("Названия классов сохранены:", CLASSES_FILE)


if __name__ == "__main__":
    main()
