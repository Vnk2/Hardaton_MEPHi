import base64
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import json
import os

from adapter_apd import capture_stereo_pair, process_images

# Вспомогательные функции для вёрстки и плавного Canvas
def img_to_b64(img: np.ndarray) -> str:
  _, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
  return base64.b64encode(buf).decode()


def box_text(cls_name: str, text: str) -> str:
  return f"<{cls_name}>{text}</{cls_name}>"
















# ============================================================================================
#                                      Вёрстка сайта
# ============================================================================================



def render_smooth_blender(vis_img: np.ndarray, ir_img: np.ndarray):
  vis_b64 = img_to_b64(vis_img)
  ir_b64 = img_to_b64(ir_img)

  js_script = f"""
    <div style="display: flex; justify-content: center; align-items: center; width: 100%;">
        <canvas id="blendCanvas" style="max-width: 100%; max-height: 360px; border-radius: 10px; border: 2px solid #44474e; display: block;"></canvas>
    </div>
    <div style="display: flex; align-items: center; gap: 15px; margin-top: 14px; font-family: sans-serif; padding: 0 10px;">
        <span style="color: #ff2e2e; font-weight: 800; font-size: 20px;">ВД</span>
        <input type="range" id="alphaSlider" min="0" max="1" step="0.01" value="0.5" style="flex: 1; accent-color: #ff2e2e; cursor: pointer;">
        <span style="color: #ff2e2e; font-weight: 800; font-size: 20px;">ИК</span>
    </div>
    <p id="pctLabel" style="text-align: center; font-size: 12px; color: #888; font-family: sans-serif; margin: 4px 0 0 0;">50% ВД / 50% ИК</p>
    <script>
        const canvas = document.getElementById('blendCanvas');
        const ctx = canvas.getContext('2d');
        const slider = document.getElementById('alphaSlider');
        const pctLabel = document.getElementById('pctLabel');
        const imgVis = new Image();
        const imgIr = new Image();
        imgVis.src = "data:image/jpeg;base64,{vis_b64}";
        imgIr.src = "data:image/jpeg;base64,{ir_b64}";

        let loaded = 0;
        function init() {{
            loaded++;
            if (loaded === 2) {{
                canvas.width = imgVis.width;
                canvas.height = imgVis.height;
                draw();
            }}
        }}
        imgVis.onload = init;
        imgIr.onload = init;
        slider.addEventListener('input', draw);

        function draw() {{
            const alpha = parseFloat(slider.value);
            const irPct = Math.round(alpha * 100);
            pctLabel.innerText = `${{100 - irPct}}% ВД / ${{irPct}}% ИК`;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.globalAlpha = 1.0;
            ctx.drawImage(imgVis, 0, 0);
            ctx.globalAlpha = alpha;
            ctx.drawImage(imgIr, 0, 0);
        }}
    </script>
    """
  components.html(js_script, height=445)








@st.fragment(run_every=2 if st.session_state.get("mode") == "camera" else None)
def render_dashboard_content(vis_img=None, ir_img=None):
  vis_annotated, ir_aligned, defects_list = None, None, []

  # --- ЗАМЕНИТЬ ВСЁ ВНУТРИ ЭТОГО IF (со 106 по 130 строку) ---
  if st.session_state.get("mode") == "camera":
    vis_path = "shared_folder/vis_marked.png"
    ir_path = "shared_folder/ir_aligned.png"
    rep_path = "shared_folder/report.json"
    flag_path = "shared_folder/ready.flag"

    # Ждем появления файла-флага от коллег
    if os.path.exists(flag_path):
      v_img = cv2.imread(vis_path)
      i_img = cv2.imread(ir_path)

      if v_img is not None and i_img is not None:
        st.session_state.last_vis = v_img
        st.session_state.last_ir = i_img
        st.session_state.last_mtime = os.path.getmtime(flag_path)

        if os.path.exists(rep_path):
          try:
            with open(rep_path, "r", encoding="utf-8") as f:
              st.session_state.last_report = json.load(f)
          except Exception:
            pass

        # Удаляем флаг после успешного чтения, чтобы ждать следующую партию
        try:
          os.remove(flag_path)
        except Exception:
          pass

    vis_annotated = st.session_state.get("last_vis")
    ir_aligned = st.session_state.get("last_ir")
    defects_list = st.session_state.get("last_report", [])
  # --- КОНЕЦ ЗАМЕНЫ (дальше идет ваш старый else:) ---


  # --- РЕЖИМ ФАЙЛОВ (ваша старая логика) ---
  else:
    if vis_img is not None and ir_img is not None:
      vis_annotated, ir_aligned, defects_list = process_images(vis_img, ir_img)

  # --- ОТРИСОВКА СЛАЙДЕРА И ТАБЛИЦЫ ---
  if vis_annotated is not None and ir_aligned is not None:
    render_smooth_blender(vis_annotated, ir_aligned)
  else:
    wait_text = (
        "Ожидание снимков из общей папки..."
        if st.session_state.get("mode") == "camera"
        else "Ожидание снимков ВД и ИК..."
    )
    st.markdown(
        f'<p class="placeholder-box">{wait_text}</p>', unsafe_allow_html=True
    )
    st.markdown(
        '<p style="display:flex; justify-content:space-between; padding: 12px'
        ' 15px 0 15px; color:#ff2e2e; font-weight:800;'
        ' font-size:20px;"><span>ВД</span><span>ИК</span></p>',
        unsafe_allow_html=True,
    )

  st.markdown('<hr class="red-divider">', unsafe_allow_html=True)
  st.markdown('<p class="white-title">ОТЧЕТ</p>', unsafe_allow_html=True)

  if defects_list:
    df = pd.DataFrame(defects_list)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "📥 Скачать отчет (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        "report.csv",
        "text/csv",
        key=f"dl_btn_{st.session_state.get('last_mtime', 'files')}",
    )
  else:
    st.markdown(
        '<p style="text-align:center; color:#7d828a;">Данные для отчета'
        " появятся после загрузки или съемки кадров</p>",
        unsafe_allow_html=True,
    )












st.set_page_config(
    page_title="Диагностика электрощитового оборудования",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "mode" not in st.session_state:
  st.session_state.mode = "files"
if "cam_vis" not in st.session_state:
  st.session_state.cam_vis = None
if "cam_ir" not in st.session_state:
  st.session_state.cam_ir = None

st.markdown(
    """
<style>
    header[data-testid="stHeader"] { display: none; }
    .stApp { background-color: #16171a; color: #e6e6e6; }
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 98% !important;
    }
    /* Заполненная серая панель для правой колонки с меню */
    div[data-testid="stColumn"]:has(.right-panel-anchor) {
        background-color: #2b2e33 !important;
        border: 2px solid #52565e !important;
        border-radius: 16px !important;
        padding: 20px 20px !important;
        min-height: 94vh !important;
        box-shadow: -4px 0 20px rgba(0, 0, 0, 0.45);
    }
    /* Верхний баннер */
    .top-banner-wrap {
        background-color: #26292e;
        border: 1px solid #454952;
        border-radius: 10px;
        display: flex;
        align-items: stretch;
        justify-content: space-between;
        overflow: hidden;
        margin-bottom: 14px;
    }
    .banner-text {
        color: #ff2e2e;
        font-weight: 800;
        font-size: 15px;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        padding: 12px 18px;
        display: flex;
        align-items: center;
        line-height: 1.3;
    }
    .banner-time {
        background-color: #1f2126;
        border-left: 2px solid #454952;
        color: #ff2e2e;
        font-weight: 900;
        font-size: 30px;
        letter-spacing: 1px;
        padding: 0 22px;
        display: flex;
        align-items: center;
        justify-content: center;
        white-space: nowrap;
    }
    /* Главный заголовок МЕНЮ в верхней части правой панели */
    .menu-header {
        color: #f0f0f0 !important;
        font-weight: 900 !important;
        font-size: 34px !important;
        letter-spacing: 3px !important;
        text-align: center !important;
        text-transform: uppercase !important;
        margin: 0 0 12px 0 !important;
        padding-bottom: 10px !important;
        border-bottom: 2px solid #454952 !important;
    }
    /* Увеличенный шрифт для заголовков РЕЖИМ, ВСТАВЬТЕ СНИМКИ, ФОТО, РЕЗУЛЬТАТ, ВД, ИК */
    .red-title {
        color: #ff2e2e !important;
        font-weight: 900 !important;
        font-size: 30px !important;
        line-height: 1.15 !important;
        letter-spacing: 1.5px !important;
        text-align: center !important;
        text-transform: uppercase !important;
        margin: 10px 0 16px 0 !important;
    }
    .white-title {
        color: #f0f0f0;
        font-weight: 700;
        font-size: 20px;
        letter-spacing: 1.5px;
        text-align: center;
        text-transform: uppercase;
        margin: 6px 0 12px 0;
    }
    .red-divider { border: none; height: 2px; background-color: #ff2e2e; margin: 18px 0; }
    .placeholder-box {
        background-color: #26292e; border: 2px solid #454952; border-radius: 12px;
        height: 360px; display: flex; align-items: center; justify-content: center; color: #7d828a;
    }
    .mini-box {
        background-color: #1f2126; border: 2px solid #454952; border-radius: 10px;
        height: 120px; display: flex; align-items: center; justify-content: center; color: #7d828a; font-size: 13px;
    }
    .icon-aligned {
        display: flex;
        justify-content: center;
        align-items: center;
        height: 44px;
        margin-top: -14px;
    }
    /* Красный тумблер */
    div[data-testid="stColumn"]:has(.right-panel-anchor) div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:has(.toggle-track-left) button,
    div[data-testid="stColumn"]:has(.right-panel-anchor) div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:has(.toggle-track-right) button {
        background: linear-gradient(180deg, #ff3b3b 0%, #c41414 100%) !important;
        border: 2px solid #ff7a7a !important;
        border-radius: 999px !important;
        height: 44px !important;
        min-height: 44px !important;
        padding: 0 !important;
        position: relative !important;
        box-shadow: inset 0 2px 5px rgba(0,0,0,0.35), 0 0 14px rgba(255,46,46,0.45) !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stColumn"]:has(.right-panel-anchor) div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:has(.toggle-track-left) button::after {
        content: "";
        position: absolute;
        top: 4px;
        left: 6px;
        width: 32px;
        height: 32px;
        background: radial-gradient(circle at 30% 30%, #ffffff, #dcdcdc);
        border-radius: 50%;
        box-shadow: 0 2px 6px rgba(0,0,0,0.55);
    }
    div[data-testid="stColumn"]:has(.right-panel-anchor) div[data-testid="stHorizontalBlock"] div[data-testid="stColumn"]:has(.toggle-track-right) button::after {
        content: "";
        position: absolute;
        top: 4px;
        right: 6px;
        width: 32px;
        height: 32px;
        background: radial-gradient(circle at 30% 30%, #ffffff, #dcdcdc);
        border-radius: 50%;
        box-shadow: 0 2px 6px rgba(0,0,0,0.55);
    }
</style>
""",
    unsafe_allow_html=True,
)
















left_col, right_col = st.columns([2.2, 1], gap="large")
vis_img, ir_img = None, None

FOLDER_SVG = """
<div class="icon-aligned">
<svg width="46" height="46" viewBox="0 0 24 24" fill="#f5b041" stroke="#d68910" stroke-width="1.5">
  <path d="M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6z"/>
</svg>
</div>
"""

CAMERA_SVG = """
<div class="icon-aligned">
<svg width="46" height="46" viewBox="0 0 24 24" fill="#d0d5dd" stroke="#667085" stroke-width="1.5">
  <path d="M4 7h3l2-2h6l2 2h3a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2z"/>
  <circle cx="12" cy="13" r="3.5" fill="#1f2126" stroke="#ff2e2e" stroke-width="1.8"/>
</svg>
</div>
"""

# --- ПРАВАЯ КОЛОНКА (БОКОВОЙ ВИДЖЕТ МЕНЮ) ---
with right_col:
  st.markdown('<span class="right-panel-anchor"></span>', unsafe_allow_html=True)
  st.markdown('<p class="menu-header">МЕНЮ</p>', unsafe_allow_html=True)
  st.markdown('<p class="red-title">РЕЖИМ</p>', unsafe_allow_html=True)

  sw1, sw2, sw3 = st.columns([1, 1.3, 1], vertical_alignment="center")
  with sw1:
    st.markdown(FOLDER_SVG, unsafe_allow_html=True)
  with sw2:
    anchor_cls = (
        "toggle-track-left"
        if st.session_state.mode == "files"
        else "toggle-track-right"
    )
    st.markdown(f'<span class="{anchor_cls}"></span>', unsafe_allow_html=True)
    if st.button(
        " ",
        key="mode_toggle",
        use_container_width=True,
        help="Переключить режим (Файлы / Камера)",
    ):
      st.session_state.mode = (
          "camera" if st.session_state.mode == "files" else "files"
      )
      st.rerun()
  with sw3:
    st.markdown(CAMERA_SVG, unsafe_allow_html=True)

  st.markdown('<hr class="red-divider">', unsafe_allow_html=True)

  if st.session_state.mode == "files":
    st.markdown(
        '<p class="red-title">ВСТАВЬТЕ<br>СНИМКИ</p>', unsafe_allow_html=True
    )
    u1, u2 = st.columns(2)
    with u1:
      f_vis = st.file_uploader(
          "ВД",
          type=["png", "jpg", "jpeg"],
          key="up_vis",
          label_visibility="collapsed",
      )
      st.markdown('<p class="red-title">ВД</p>', unsafe_allow_html=True)
    with u2:
      f_ir = st.file_uploader(
          "ИК",
          type=["png", "jpg", "jpeg"],
          key="up_ir",
          label_visibility="collapsed",
      )
      st.markdown('<p class="red-title">ИК</p>', unsafe_allow_html=True)

    if f_vis and f_ir:
      vis_img = cv2.imdecode(
          np.frombuffer(f_vis.read(), np.uint8), cv2.IMREAD_COLOR
      )
      ir_img = cv2.imdecode(
          np.frombuffer(f_ir.read(), np.uint8), cv2.IMREAD_COLOR
      )
  else:  # =========================== Замена
    st.markdown('<p class="red-title">СКАНИРОВАНИЕ</p>', unsafe_allow_html=True)
    st.markdown(
        """
            <div style="
                background-color: #1f2126;
                border: 2px solid #454952;
                border-radius: 12px;
                padding: 24px 16px;
                text-align: center;
                margin-top: 10px;
            ">
                <div style="color: #2ecc71; font-weight: 800; font-size: 16px; letter-spacing: 1px; margin-bottom: 8px;">
                    ● МОНИТОРИНГ АКТИВЕН
                </div>
                <div style="color: #8b9098; font-size: 13px; line-height: 1.4;">
                    Ожидание и автоматический прием кадров из общей папки (интервал: 2 сек)
                </div>
            </div>
            """,
        unsafe_allow_html=True,
    )

# --- ЛЕВАЯ КОЛОНКА (РЕЗУЛЬТАТ НАЛОЖЕНИЯ + ОТЧЕТ) ---
with left_col:
  now_str = datetime.now().strftime("%H:%M")
  st.markdown(
      f"""
        <div class="top-banner-wrap">
            <div class="banner-text">РАННЕЕ ОБНАРУЖЕНИЕ АНОМАЛИЙ И ЛОКАЛЬНЫХ ПЕРЕГРЕВОВ В ЭЛЕКТРОЩИТОВОМ ОБОРУДОВАНИИ</div>
            <div class="banner-time">{now_str}</div>
        </div>
    """,
      unsafe_allow_html=True,
  )
  st.markdown(
      '<p class="white-title">РЕЗУЛЬТАТ НАЛОЖЕНИЯ</p>', unsafe_allow_html=True
  )

  # Вместо всего удаленного кода оставляем только вызов нашей новой функции:
  render_dashboard_content(vis_img, ir_img)