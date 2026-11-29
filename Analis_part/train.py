
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

import torch
import torchvision.transforms as T
import numpy as np

import random
import shutil
import hashlib


# ==================================================
# 1. НАСТРОЙКИ
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

SOURCE = BASE_DIR / "new_data" / "processed"

# Используем boards или boards_wide
SOURCE_FOLDER = "boards"

OUTPUT = BASE_DIR / "dataset_yolo"

MODEL_NAME = "yolo26n-cls.pt"

IMAGE_SIZE = 512
EPOCHS = 120
BATCH_SIZE = 8

TRAIN_RATIO = 0.80

CLASSES = ["1", "2", "3", "4", "5", "6"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ==================================================
# 2. ПРОВЕРКА ИСТОЧНИКОВ
# ==================================================

print("\n========== ПРОВЕРКА ДАТАСЕТА ==========")

class_images = {}
global_hashes = {}

for class_name in CLASSES:

    folder = SOURCE / class_name / SOURCE_FOLDER

    if not folder.exists():
        raise FileNotFoundError(
            f"Не найдена папка: {folder}"
        )

    images = [
        path for path in folder.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    valid_images = []

    for image_path in images:

        try:
            with Image.open(image_path) as image:
                image.verify()

            # Проверка содержимого файла
            file_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            if file_hash in global_hashes:

                previous_class = global_hashes[file_hash]

                if previous_class != class_name:
                    raise ValueError(
                        "\nОДИНАКОВОЕ ИЗОБРАЖЕНИЕ "
                        "НАЙДЕНО В РАЗНЫХ КЛАССАХ!\n"
                        f"Класс: {previous_class} и {class_name}\n"
                        f"Файл: {image_path}"
                    )

                print(
                    "Дубликат в одном классе пропущен:",
                    image_path.name
                )
                continue

            global_hashes[file_hash] = class_name

            valid_images.append(image_path)

        except ValueError:
            raise

        except Exception as error:
            print("Повреждённое изображение:", image_path)
            print("Причина:", error)

    if len(valid_images) < 4:
        raise ValueError(
            f"Слишком мало изображений для класса {class_name}"
        )

    class_images[class_name] = valid_images

    print(
        f"Плата {class_name}: "
        f"{len(valid_images)} изображений"
    )


# ==================================================
# 3. СОЗДАНИЕ TRAIN / VAL
# ==================================================

if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

print("\n========== ПОДГОТОВКА TRAIN / VAL ==========")

for class_name in CLASSES:

    images = class_images[class_name].copy()

    random.shuffle(images)

    split_index = max(
        1,
        min(
            len(images) - 1,
            int(len(images) * TRAIN_RATIO)
        )
    )

    train_images = images[:split_index]
    val_images = images[split_index:]

    print(f"\nПлата {class_name}")
    print("Train:", len(train_images))
    print("Val:", len(val_images))

    for split_name, image_list in [
        ("train", train_images),
        ("val", val_images)
    ]:

        output_folder = (
            OUTPUT / split_name / class_name
        )

        output_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        for index, image_path in enumerate(image_list):

            # Копируем оригинал без изменения размера
            destination = output_folder / (
                f"{index:04d}_{image_path.stem}"
                f"{image_path.suffix.lower()}"
            )

            shutil.copy2(
                image_path,
                destination
            )

print("\nДатасет подготовлен!")


# ==================================================
# 4. СОБСТВЕННАЯ ПРЕДОБРАБОТКА YOLO
# ==================================================

from ultralytics.data.augment import ClassifyLetterBox
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.models.yolo.classify import ClassificationTrainer


class BoardDataset(ClassificationDataset):

    def __init__(
        self,
        root,
        args,
        augment=False,
        prefix="",
        names=None
    ):

        super().__init__(
            root,
            args,
            augment,
            prefix,
            names
        )

        # Масштабирование с сохранением всей платы
        letterbox = T.Compose([
            np.asarray,
            ClassifyLetterBox(args.imgsz),
            T.ToPILImage()
        ])

        if augment:

            self.torch_transforms = T.Compose([

                letterbox,

                # Небольшие изменения освещения и цвета
                T.RandomApply(
                    [
                        T.ColorJitter(
                            brightness=0.12,
                            contrast=0.12,
                            saturation=0.08
                        )
                    ],
                    p=0.5
                ),

                # Небольшой поворот изображения
                T.RandomRotation(
                    degrees=5,
                    fill=(114, 114, 114)
                ),

                T.ToTensor(),

                T.Normalize(
                    mean=[0, 0, 0],
                    std=[1, 1, 1]
                )
            ])

        else:

            # Валидация без случайных изменений
            self.torch_transforms = T.Compose([
                letterbox,

                T.ToTensor(),

                T.Normalize(
                    mean=[0, 0, 0],
                    std=[1, 1, 1]
                )
            ])


class BoardTrainer(ClassificationTrainer):

    def build_dataset(
        self,
        img_path,
        mode="train",
        batch=None
    ):

        return BoardDataset(
            root=img_path,
            args=self.args,
            augment=(mode == "train"),
            prefix=(
                "train" if mode == "train"
                else self.args.split
            ),
            names=self.data["names"]
        )


# ==================================================
# 5. ВЫБОР УСТРОЙСТВА
# ==================================================

if torch.backends.mps.is_available():

    DEVICE = "mps"
    print("\nИспользуется Apple Silicon GPU")

else:

    DEVICE = "cpu"
    print("\nИспользуется CPU")


# ==================================================
# 6. ЗАГРУЗКА МОДЕЛИ
# ==================================================

print("\n========== ЗАГРУЗКА YOLO ==========")

model = YOLO(MODEL_NAME)


# ==================================================
# 7. ОБУЧЕНИЕ
# ==================================================

print("\n========== НАЧАЛО ОБУЧЕНИЯ ==========")

model.train(

    data=str(OUTPUT),

    trainer=BoardTrainer,

    epochs=EPOCHS,

    imgsz=IMAGE_SIZE,

    batch=BATCH_SIZE,

    patience=25,

    workers=0,

    device=DEVICE,

    pretrained=True,

    optimizer="AdamW",

    lr0=0.0005,

    weight_decay=0.001,

    cos_lr=True,

    dropout=0.2,

    seed=SEED,

    deterministic=True,

    project=str(BASE_DIR / "runs"),

    name="board_classifier",

    verbose=True
)


# ==================================================
# 8. СОХРАНЕНИЕ ЛУЧШЕЙ МОДЕЛИ
# ==================================================

print("\n========== СОХРАНЕНИЕ МОДЕЛИ ==========")

best_model = Path(model.trainer.best)

if best_model.exists():

    destination = BASE_DIR / "best.pt"

    shutil.copy2(
        best_model,
        destination
    )

    print("\nМОДЕЛЬ УСПЕШНО СОХРАНЕНА!")

    print("Источник:", best_model)
    print("Результат:", destination)

    print("\nКлассы модели:")
    print(model.names)

else:

    print("\nОШИБКА: best.pt не найден!")
    print("Проверяемый путь:", best_model)


print("\n========== ОБУЧЕНИЕ ЗАВЕРШЕНО ==========")
