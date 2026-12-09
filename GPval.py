import sys

from ultralytics import YOLO

from ultralytics import YOLO



def val(pt,dataYaml,save_name,conf):
    # Load a model
    model = YOLO(pt)  # load an official model
    model.eval()
    # model = YOLO("path/to/best.pt")  # load a custom model

    # Validate the model
    metrics = model.val(
        data=dataYaml,
        name=save_name,
        imgsz=960,
        # cache=True,
        project='../val',
        batch=16,
        exist_ok=True,
        conf=conf,
        # iou=0.7,
        # max_det=1000,

        # min_box_side=0,
        # min_box_area=30,
        )  # no arguments needed, dataset and settings remembered

    print(metrics.box.map)  # map50-95
    print(metrics.box.map50)  # map50
    print(metrics.box.map75)  # map75
    print(metrics.box.maps)  # a list contains map50-95 of each category

if __name__ == '__main__':
    # conf=0.3
    conf=0.001

    pt = "D0_11n_960_V2_newUltralytics"

    version="best"
    weight=rf"runs/detect/{pt}/weights/{version}.pt"

    dataYaml=rf"val_data_fire_smoke_v1.yaml"

    save_name=rf'val_{pt}_{version}_conf{conf}'     # 测试数据保存名


    val(weight,dataYaml,save_name,conf)