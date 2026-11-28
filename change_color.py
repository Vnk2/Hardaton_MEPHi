import cv2

# Загружаем чёрно-белую тепловую карту
image = cv2.imread("thermal_av_usb.png", cv2.IMREAD_GRAYSCALE)

# Преобразуем в оттенки красного
red_heatmap = cv2.applyColorMap(image, cv2.COLORMAP_HOT)

# Сохраняем результат
cv2.imwrite("red_heatmap.png", red_heatmap)

# Показываем результат
cv2.imshow("Red Heatmap", red_heatmap)
cv2.waitKey(0)
cv2.destroyAllWindows()