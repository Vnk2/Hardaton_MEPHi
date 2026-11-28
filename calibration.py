import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

FOLDER = Path(__file__).resolve().parent

ir = cv2.imread(str(FOLDER / "ir_calibration.png"))
rgb = cv2.imread(str(FOLDER / "rgb_calibration.png"))

if ir is None or rgb is None:
    raise ValueError("Не удалось загрузить фотографии")

ir = cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)
rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

points_ir = []
points_rgb = []
markers = []

finished = False

# Создаем два изображения
fig, (ax_ir, ax_rgb) = plt.subplots(
    1, 2, figsize=(15, 8)
)

ax_ir.imshow(ir)
ax_rgb.imshow(rgb)

ax_ir.set_title("IR")
ax_rgb.set_title("RGB")


# Масштабирование колесиком мыши
def zoom(event):

    ax = event.inaxes

    if ax not in (ax_ir, ax_rgb):
        return

    if event.xdata is None or event.ydata is None:
        return

    scale = 0.7 if event.button == "up" else 1 / 0.7

    x, y = event.xdata, event.ydata

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    ax.set_xlim([
        x + (v - x) * scale for v in xlim
    ])

    ax.set_ylim([
        y + (v - y) * scale for v in ylim
    ])

    fig.canvas.draw_idle()


# Разметка точек
def click(event):

    if event.button != 1:
        return

    if event.xdata is None or event.ydata is None:
        return

    # Не размечаем точки в режиме перемещения
    if getattr(fig.canvas.toolbar, "mode", ""):
        return

    if event.inaxes == ax_ir:

        if len(points_ir) != len(points_rgb):
            print("Теперь отметь точку на RGB")
            return

        points = points_ir

    elif event.inaxes == ax_rgb:

        if len(points_ir) <= len(points_rgb):
            print("Сначала отметь точку на IR")
            return

        points = points_rgb

    else:
        return

    x, y = event.xdata, event.ydata

    points.append([x, y])

    marker, = event.inaxes.plot(
        x, y, "r+", markersize=8
    )

    label = event.inaxes.text(
        x, y, str(len(points)),
        color="lime", fontsize=10
    )

    markers.append((marker, label))

    print(f"Точка {len(points)}: {x:.2f}, {y:.2f}")

    fig.canvas.draw_idle()


# Управление клавиатурой
def keyboard(event):

    global finished

    if event.key == "u" and markers:

        count = 1 if len(points_ir) > len(points_rgb) else 2

        for _ in range(count):

            if len(points_ir) > len(points_rgb):
                points_ir.pop()
            else:
                points_rgb.pop()

            marker, label = markers.pop()

            marker.remove()
            label.remove()

        fig.canvas.draw_idle()

    elif event.key == "enter":

        if len(points_ir) != len(points_rgb):
            print("Не все точки сопоставлены")
            return

        if len(points_ir) < 15:
            print("Нужно минимум 15 пар точек")
            return

        finished = True
        plt.close(fig)


fig.canvas.mpl_connect("scroll_event", zoom)
fig.canvas.mpl_connect("button_press_event", click)
fig.canvas.mpl_connect("key_press_event", keyboard)

plt.tight_layout()
plt.show()

if not finished:
    raise SystemExit("Калибровка отменена")


# Вычисление гомографии
points_ir = np.float32(points_ir)
points_rgb = np.float32(points_rgb)

train_ir = points_ir[:-5]
train_rgb = points_rgb[:-5]

test_ir = points_ir[-5:]
test_rgb = points_rgb[-5:]

H, mask = cv2.findHomography(
    train_ir, train_rgb, cv2.RANSAC, 3.0
)

if H is None or mask is None or mask.sum() < 4:
    raise ValueError("Не удалось вычислить гомографию")


# Проверка точности
predicted = cv2.perspectiveTransform(
    test_ir.reshape(-1, 1, 2), H
).reshape(-1, 2)

errors = np.linalg.norm(
    predicted - test_rgb, axis=1
)

print("Матрица:\n", H)
print("Ошибки:", errors)
print("Средняя ошибка:", errors.mean(), "px")
print("Максимальная ошибка:", errors.max(), "px")


# Сохранение результатов
np.save(FOLDER / "calibration.npy", H)

np.savez(
    FOLDER / "calibration_points.npz",
    points_ir=points_ir,
    points_rgb=points_rgb
)

print("Калибровка сохранена")