import cv2
import numpy as np

# Когда Руслан и Ваня добавят свои файлы (например, ruslan_cv.py и vanya_ai.py),
# просто импортируйте их функции здесь:
# from ruslan_cv import process_stereo_and_crop
# from vanya_ai import predict_board_name


# --- ЗАГЛУШКА 1: КОД РУСЛАНА ---
def ruslan_stub(vis_img: np.ndarray, ir_img: np.ndarray):
  """Принимает: 2 фото (ВД и ИК).

  Возвращает:
    1. vis_marked (np.ndarray) — фото ВД с рамками и номерами (1, 2...)
    2. ir_aligned (np.ndarray) — выровненное ИК-фото (для ползунка ВД <-> ИК)
    3. crops_dict (dict[int, np.ndarray]) — вырезанные мини-картинки плат {номер:
    картинка}
    4. temps_dict (dict[int, str]) — температура по номерам {номер: "84.5 °C"}
    (если Руслан её считает)
  """
  h, w = vis_img.shape[:2]
  ir_aligned = cv2.resize(ir_img, (w, h))
  vis_marked = vis_img.copy()

  # Имитация найденных Русланом 2-х нагретых плат
  boxes = [
      (1, int(w * 0.2), int(h * 0.2), int(w * 0.45), int(h * 0.5), "84.2 °C"),
      (2, int(w * 0.55), int(h * 0.4), int(w * 0.8), int(h * 0.75), "71.8 °C"),
  ]

  crops_dict = {}
  temps_dict = {}

  for num, x1, y1, x2, y2, temp in boxes:
    # Рисуем рамку и крупный номер на фото ВД
    cv2.rectangle(vis_marked, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(
        vis_marked,
        f"#{num}",
        (x1, max(y1 - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 255),
        3,
    )

    # Вырезаем мини-картинку нагретой платы для нейросети Вани
    crops_dict[num] = vis_img[y1:y2, x1:x2].copy()
    temps_dict[num] = temp

  return vis_marked, ir_aligned, crops_dict, temps_dict


# --- ЗАГЛУШКА 2: КОД ВАНИ (НЕЙРОСЕТЬ) ---
def vanya_stub(crop_img: np.ndarray) -> str:
  """Принимает: вырезанную мини-картинку платы от Руслана.

  Возвращает: строку с названием платы (например, 'Плата управления ПЛК-1').
  """
  # Имитация ответа нейросети Вани
  return "Плата управления ПЛК-1"


# =====================================================================
# ГЛАВНАЯ ФУНКЦИЯ-СВЯЗКА ДЛЯ САЙТА (ЕЁ ВЫЗЫВАЕТ app.py)
# =====================================================================
def process_images(
    vis_img: np.ndarray, ir_img: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
  # 1. Запускаем код Руслана (получаем размеченное фото и словарь вырезанных плат)
  vis_marked, ir_aligned, crops_dict, temps_dict = ruslan_stub(vis_img, ir_img)

  # 2. Прогоняем каждую вырезанную плату через нейросеть Вани
  report_rows = []
  for board_num, crop_img in crops_dict.items():
    board_title = vanya_stub(crop_img)
    temp_val = temps_dict.get(board_num, "—")

    # Формируем строку таблицы строго по вашим требованиям (без колонки "Статус")
    report_rows.append({
        "№ платы": board_num,
        "Название платы": board_title,
        "Температура": temp_val,
    })

  return vis_marked, ir_aligned, report_rows

def capture_stereo_pair() -> tuple[np.ndarray, np.ndarray]:
  vis = np.zeros((480, 640, 3), dtype=np.uint8)
  ir = np.zeros((480, 640, 3), dtype=np.uint8)
  return vis, ir
