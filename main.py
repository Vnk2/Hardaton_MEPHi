from warm_connection import save_thermal_photo
from color_camera import save_rgb_photo
from pathlib import Path
from Termal_find_part import execute_file, first_check
from Termal_find_part import multiframe
from Analis_part import predict


THERMAL_DIR = Path(__file__).resolve().parent / "thermal_photo"
RGB_DIR = Path(__file__).resolve().parent / "color_file"

def clean_photos(directory, limit=5):
    photos = sorted(
        directory.glob("*.png"),
        key=lambda p: p.stat().st_mtime
    )

    while len(photos) > limit:
        oldest = photos.pop(0)
        oldest.unlink()
        print(f"Удалено: {oldest}")

while True:

    save_thermal_photo()
    clean_photos(THERMAL_DIR)

    if first_check:
        save_rgb_photo()
        clean_photos(RGB_DIR)
        a = execute_file.main()
        if a > 0:
            BASE_DIR = Path(__file__).resolve().parent / "Termal_find_part" / "termal_analis_final"

            # Находим последнюю папку ta_i
            # Находим последнюю папку ta_i
            folders = [
                p for p in BASE_DIR.glob("ta_*")
                if p.is_dir() and p.name[3:].isdigit()
            ]

            if folders:
                last_folder = max(folders, key=lambda p: int(p.name[3:]))

                boards_dir = last_folder / "boards"

                flag = 0

                for board in sorted(boards_dir.glob("*.png")):
                    q = predict.predict(str(board.resolve()))
                    print("Перегрев в модуле", q["class"])

                    if int(q["class"]) > 0:
                        flag = 1

                if flag == 1:
                    multiframe.main()






