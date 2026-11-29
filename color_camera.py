from pathlib import Path
import os
import sys
import time
from ctypes import byref, cast, c_ubyte, POINTER, memset, sizeof
import cv2
import numpy as np

MVS_PYTHON_DIR = r"C:\Program Files (x86)\MVS\Development\Samples\Python\MvImport"
MFS_CONFIG_PATH = r"C:\Users\Honor\Downloads\MV-CU120-10UC_DA8242912.mfs"

DATASET_DIR = Path(__file__).resolve().parent / "color_file"

if os.path.isdir(MVS_PYTHON_DIR) and MVS_PYTHON_DIR not in sys.path:
    sys.path.insert(0, MVS_PYTHON_DIR)

from MvCameraControl_class import (
    MvCamera,
    MV_CC_DEVICE_INFO_LIST,
    MV_CC_DEVICE_INFO,
    MV_GIGE_DEVICE,
    MV_USB_DEVICE,
    MV_FRAME_OUT_INFO_EX,
)

from CameraParams_header import (
    MVCC_INTVALUE_EX,
    MV_CC_PIXEL_CONVERT_PARAM,
)

from PixelType_header import PixelType_Gvsp_BGR8_Packed


def make_sample_name(index: int) -> str:
    return f"col_{index}.png"


def next_start_index(folder: Path) -> int:
    nums = [
        int(p.stem[4:])
        for p in folder.glob("col_*.png")
        if p.stem[4:].isdigit()
    ]

    return max(nums, default=0) + 1


def list_hikrobot_devices() -> MV_CC_DEVICE_INFO_LIST:
    """Перечисляет подключённые камеры Hikrobot."""

    device_list = MV_CC_DEVICE_INFO_LIST()
    memset(byref(device_list), 0, sizeof(device_list))

    ret = MvCamera.MV_CC_EnumDevices(
        MV_GIGE_DEVICE | MV_USB_DEVICE,
        device_list
    )

    if ret != 0:
        raise RuntimeError(
            f"Ошибка перечисления устройств Hikrobot: {hex(ret)}"
        )


    for i in range(device_list.nDeviceNum):
        info = cast(
            device_list.pDeviceInfo[i],
            POINTER(MV_CC_DEVICE_INFO)
        ).contents

        if info.nTLayerType == MV_USB_DEVICE:
            raw_model = bytes(
                info.SpecialInfo.stUsb3VInfo.chModelName
            ).split(b"\x00", 1)[0]

            raw_serial = bytes(
                info.SpecialInfo.stUsb3VInfo.chSerialNumber
            ).split(b"\x00", 1)[0]

        else:
            print(f"[{i}] Тип интерфейса: {info.nTLayerType}")

    return device_list


def open_hikrobot(device_index: int = 0) -> MvCamera:
    """Открывает камеру и запускает захват кадров."""

    device_list = list_hikrobot_devices()

    if device_list.nDeviceNum == 0:
        raise RuntimeError(
            "Камера Hikrobot не найдена. "
            "Проверьте кабель USB и закройте окно MVS."
        )

    if not 0 <= device_index < device_list.nDeviceNum:
        raise IndexError(
            f"Индекс {device_index} вне диапазона "
            f"(доступно: {device_list.nDeviceNum})"
        )

    cam = MvCamera()

    dev_info = cast(
        device_list.pDeviceInfo[device_index],
        POINTER(MV_CC_DEVICE_INFO)
    ).contents

    if cam.MV_CC_CreateHandle(dev_info) != 0:
        raise RuntimeError("Не удалось создать handle камеры")

    ret_open = cam.MV_CC_OpenDevice()

    if ret_open != 0:
        cam.MV_CC_DestroyHandle()

        raise RuntimeError(
            f"Не удалось открыть камеру: {hex(ret_open)}"
        )

    if os.path.isfile(MFS_CONFIG_PATH):
        ret_load = cam.MV_CC_FeatureLoad(MFS_CONFIG_PATH)

        if ret_load != 0:
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()

            raise RuntimeError(
                f"Не удалось загрузить конфиг MFS: {hex(ret_load)}"
            )
    else:
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()

        raise FileNotFoundError(
            f"Файл конфига не найден: {MFS_CONFIG_PATH}"
        )

    cam.MV_CC_SetEnumValueByString("TriggerMode", "Off")

    if cam.MV_CC_StartGrabbing() != 0:
        cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()

        raise RuntimeError("Не удалось запустить захват кадров")

    return cam


def grab_bgr_frame(
    cam: MvCamera,
    timeout_ms: int = 1000
) -> np.ndarray:
    """Получает кадр с камеры в формате BGR."""

    payload = MVCC_INTVALUE_EX()
    memset(byref(payload), 0, sizeof(payload))

    if cam.MV_CC_GetIntValueEx("PayloadSize", payload) != 0:
        raise RuntimeError("Не удалось прочитать PayloadSize")

    buf_size = int(payload.nCurValue)
    src_buf = (c_ubyte * buf_size)()

    frame_info = MV_FRAME_OUT_INFO_EX()
    memset(byref(frame_info), 0, sizeof(frame_info))

    ret = cam.MV_CC_GetOneFrameTimeout(
        src_buf,
        buf_size,
        frame_info,
        timeout_ms
    )

    if ret != 0:
        raise RuntimeError(
            f"Таймаут или ошибка получения кадра: {hex(ret)}"
        )

    bgr_size = (
        int(frame_info.nWidth)
        * int(frame_info.nHeight)
        * 3
    )

    bgr_buf = (c_ubyte * bgr_size)()

    convert_param = MV_CC_PIXEL_CONVERT_PARAM()
    memset(byref(convert_param), 0, sizeof(convert_param))

    convert_param.nWidth = frame_info.nWidth
    convert_param.nHeight = frame_info.nHeight
    convert_param.pSrcData = src_buf
    convert_param.nSrcDataLen = frame_info.nFrameLen
    convert_param.enSrcPixelType = frame_info.enPixelType
    convert_param.enDstPixelType = PixelType_Gvsp_BGR8_Packed
    convert_param.pDstBuffer = bgr_buf
    convert_param.nDstBufferSize = bgr_size

    if cam.MV_CC_ConvertPixelType(convert_param) != 0:
        raise RuntimeError(
            "Ошибка конвертации пиксельного формата в BGR8"
        )

    frame = np.frombuffer(
        bgr_buf,
        dtype=np.uint8
    ).reshape(
        (frame_info.nHeight, frame_info.nWidth, 3)
    )

    return frame.copy()


def save_rgb_photo(

    output_dir: Path = DATASET_DIR,
    device_index: int = 0,
) -> Path:
    """Делает один снимок и сохраняет его в color_file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    shot_id = next_start_index(output_dir)

    MvCamera.MV_CC_Initialize()
    cam = None

    try:
        cam = open_hikrobot(device_index=device_index)

        frame = None

        for _ in range(3):
            frame = grab_bgr_frame(cam)

        out_path = output_dir / make_sample_name(shot_id)

        if frame is None or not cv2.imwrite(str(out_path), frame):
            raise RuntimeError(
                f"Не удалось сохранить кадр: {out_path}"
            )


        return out_path

    finally:
        if cam is not None:
            cam.MV_CC_StopGrabbing()
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()

        MvCamera.MV_CC_Finalize()


def show_rgb_preview(
    output_dir: Path = DATASET_DIR,
    device_index: int = 0,
    auto_interval_sec: float = 0.5,
) -> None:
    """Живой просмотр и сохранение фотографий."""

    output_dir.mkdir(parents=True, exist_ok=True)

    shot_id = next_start_index(output_dir)

    auto_save = False
    last_auto = 0.0

    MvCamera.MV_CC_Initialize()
    cam = None

    try:
        cam = open_hikrobot(device_index=device_index)


        while True:
            frame = grab_bgr_frame(cam)
            now = time.monotonic()

            if auto_save and (now - last_auto) >= auto_interval_sec:

                out_path = output_dir / make_sample_name(shot_id)

                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(
                        f"Не удалось сохранить кадр: {out_path}"
                    )


                shot_id += 1
                last_auto = now

            preview = (
                cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                if frame.shape[1] > 1600
                else frame
            )

            cv2.imshow("Hikrobot MV-CU120-10UC", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):

                out_path = output_dir / make_sample_name(shot_id)

                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(
                        f"Не удалось сохранить кадр: {out_path}"
                    )



                shot_id += 1

            elif key == ord("a"):

                auto_save = not auto_save
                last_auto = now

            elif key == ord("q"):
                break

    finally:
        if cam is not None:
            cam.MV_CC_StopGrabbing()
            cam.MV_CC_CloseDevice()
            cam.MV_CC_DestroyHandle()

        MvCamera.MV_CC_Finalize()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    save_rgb_photo()

    # show_rgb_preview()