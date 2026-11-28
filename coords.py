import cv2
import matplotlib.pyplot as plt
from pathlib import Path

FOLDER = Path(__file__).resolve().parent

rgb = cv2.imread(str(FOLDER / "rgb.png"))

if rgb is None:
    raise ValueError("Фотография не найдена")

rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

fig, ax = plt.subplots(figsize=(14, 9))

ax.imshow(rgb)
ax.set_title("Select a point")

marker = None


# Масштабирование колесиком мыши
def zoom(event):

    if event.inaxes != ax:
        return

    x, y = event.xdata, event.ydata

    scale = 0.7 if event.button == "up" else 1 / 0.7

    ax.set_xlim([
        x + (v - x) * scale for v in ax.get_xlim()
    ])

    ax.set_ylim([
        y + (v - y) * scale for v in ax.get_ylim()
    ])

    fig.canvas.draw_idle()


# Получение координат при нажатии
def click(event):

    global marker

    if event.inaxes != ax or event.button != 1:
        return

    if getattr(fig.canvas.toolbar, "mode", ""):
        return

    x = round(event.xdata)
    y = round(event.ydata)

    print(f"X = {x}, Y = {y}")

    if marker is not None:
        marker.remove()

    marker, = ax.plot(x, y, "r+", markersize=12)

    ax.set_title(f"X = {x}, Y = {y}")

    fig.canvas.draw_idle()


fig.canvas.mpl_connect("scroll_event", zoom)
fig.canvas.mpl_connect("button_press_event", click)

plt.tight_layout()
plt.show()