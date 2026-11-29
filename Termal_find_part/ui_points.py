"""Общее окно для точной разметки с увеличением колёсиком."""
import matplotlib.pyplot as plt


def select_points(images, titles, min_pairs, exact_pairs=None):
    fig, axes = plt.subplots(1, len(images), figsize=(15, 8), squeeze=False)
    axes = list(axes[0])
    points = [[] for _ in images]
    marks = []
    finished = False
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title)

    def zoom(event):
        ax = event.inaxes
        if ax not in axes or event.xdata is None or event.ydata is None:
            return
        k = 0.7 if event.button == 'up' else 1/0.7
        x, y = event.xdata, event.ydata
        ax.set_xlim([x+(v-x)*k for v in ax.get_xlim()])
        ax.set_ylim([y+(v-y)*k for v in ax.get_ylim()])
        fig.canvas.draw_idle()

    def click(event):
        if event.inaxes not in axes or event.button != 1 or event.xdata is None or event.ydata is None:
            return
        if getattr(getattr(fig.canvas, 'toolbar', None), 'mode', ''):
            return
        i = axes.index(event.inaxes)
        expected = sum(map(len, points)) % len(images)
        if i != expected:
            print('Следующее окно:', titles[expected])
            return
        if exact_pairs is not None and len(points[i]) >= exact_pairs:
            return
        x, y = event.xdata, event.ydata
        h, w = images[i].shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        points[i].append([x, y])
        marker, = axes[i].plot(x, y, 'r+', markersize=10)
        text = axes[i].annotate(str(len(points[i])), (x,y), xytext=(6,6),
                                textcoords='offset points', color='lime')
        marks.append((i, marker, text))
        print(titles[i], len(points[i]), f'x={x:.2f}, y={y:.2f}')
        fig.canvas.draw_idle()

    def keyboard(event):
        nonlocal finished
        if event.key == 'u' and marks:
            i, marker, text = marks.pop()
            points[i].pop()
            marker.remove(); text.remove()
            fig.canvas.draw_idle()
        elif event.key == 'enter':
            counts = list(map(len, points))
            if len(set(counts)) != 1 or counts[0] < min_pairs or (exact_pairs is not None and counts[0] != exact_pairs):
                print('Недостаточно точек или есть незавершённая пара:', counts)
                return
            finished = True
            plt.close(fig)
        elif event.key == 'escape':
            plt.close(fig)

    fig.canvas.mpl_connect('scroll_event', zoom)
    fig.canvas.mpl_connect('button_press_event', click)
    fig.canvas.mpl_connect('key_press_event', keyboard)
    print('Колесо — зум; ЛКМ — точка; U — отменить один клик; Enter — сохранить; Esc — выход')
    plt.tight_layout()
    plt.show()
    if not finished:
        raise SystemExit('Разметка отменена')
    return points
