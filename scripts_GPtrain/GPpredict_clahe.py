import cv2
from pathlib import Path
import os
from scipy.constants import pt

from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.ops import Profile

def apply_clahe_bgr(img_bgr, clip_limit=2.0, tile_grid_size=(16, 16)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def run_yolo_ab_test(weights_path: str, image_dir: str, out_dir: str, conf: float = 0.25):
    model = YOLO(weights_path)
    out_orig = Path(out_dir) / "orig"
    out_clahe = Path(out_dir) / "clahe"
    out_orig.mkdir(parents=True, exist_ok=True)
    out_clahe.mkdir(parents=True, exist_ok=True)

    if os.path.isfile(image_dir):
        img_paths=[Path(image_dir)]
    else:
        img_paths = list(Path(image_dir).glob("*.*"))

    # 累计 CLAHE 耗时（秒）——和 predictor 里多个 Profile 累加同一套路
    clahe_profiler = Profile()
    n = 0

    for p in img_paths:
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue

        img = cv2.imread(str(p))
        if img is None:
            LOGGER.warning(f"无法读取: {p}")
            continue
        with clahe_profiler:
            img_clahe = apply_clahe_bgr(img, clip_limit=3.0, tile_grid_size=(16, 16))
        clahe_ms = clahe_profiler.dt * 1e3  # 本次耗时，毫秒



        res_orig = model.predict(img, conf=conf, verbose=False)[0]
        res_clahe = model.predict(img_clahe, conf=conf, verbose=False)[0]

        cv2.imwrite(str(out_orig / p.name), res_orig.plot())
        cv2.imwrite(str(out_clahe / p.name), res_clahe.plot())

        n+=1
        LOGGER.info(
            f'{p.name}:origne_boxes={len(res_orig.boxes)} | clahe_boxes={len(res_clahe.boxes)} | '
            f'clahe_time={clahe_ms}ms'
        )
    if n>1:
        LOGGER.info(
            f"CLAHE speed: {clahe_profiler.t * 1e3 / n:.1f}ms per image "
            f"({n} images, total {clahe_profiler.t * 1e3:.1f}ms)"
        )

if __name__ == "__main__":
    version='best'
    pt='G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD23'
    pt='D10_11n_960_newUltral_maxdet800_nbs64_partmerged'
    weight=fr'./runs/detect/{pt}/weights/{version}.pt'

    image_dir='/home/gaoping/桌面/11111/微信图片_20261124131427_111_4.jpg'

    run_yolo_ab_test(weight, image_dir, "runs/clahe_ab", conf=0.25)