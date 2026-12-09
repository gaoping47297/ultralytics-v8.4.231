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
        imgsz=800,
        # cache=True,
        project='../val',
        batch=16,
        exist_ok=True,
        conf=conf,
        # iou=0.7,
        # max_det=1000,

        # min_box_side=0,
        # min_box_area=30,
        visualize=True,  # 保存 TP/FP/FN 匹配图，不是中间特征图
        plots=True,
        )  # no arguments needed, dataset and settings remembered

    print('map：',metrics.box.map)  # map50-95
    print('map50',metrics.box.map50)  # map50
    print('map75',metrics.box.map75)  # map75

if __name__ == '__main__':
    conf=0.5
    conf=0.001

    # pt="test_v11x_960_SGD"

    version="best"
    weight=rf"runs/detect/{pt}/weights/{version}.pt"

    dataYaml=rf"test_paiShe_simData.yaml"  # 模拟生成的小目标测试数据集+实拍数据
    # dataYaml=rf"data_balloon_smallTargetV3.yaml"  # 训练数据集

    save_name=rf'val_{pt}_{version}_conf{conf}'     # 测试数据保存名

    val(weight,dataYaml,save_name,conf)