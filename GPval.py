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


    # pt="D10_11n_960_newUltral_maxdet800_nbs128"
    # pt="D10_11n_960_newUltral_maxdet800_nbs128_orignal"
    # pt="D10_11n_960_newUltral_maxdet800_nbs64_partmerged"
    # pt="D10_11s_960_newUltral_maxdet800_nbs64_partmerged"

    # pt="D10_11n_960_newUltral_maxdet800_nbs64_partmerged"
    # pt="D10_11s_960_newUltral_maxdet800_nbs64_partmerged"
    # pt="G1_v8n_960_SL_maxdet800_SGD"
    # pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB"
    pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12"
    # pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_500e"
    # pt = "G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD23"
    pt = "G2_v11n_960_P2_maxdet800_nbs128_SGD"
    # pt=fr'G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12_noNegative'
    pt=fr'G3_v11n_960_P2P1_maxdet800_noP1detect_SGD'

    # pt=fr'H0_11x_960_maxdet800'
    pt=fr'H3_11n_960_maxdet800_nop2p1Detect'
    # pt=fr'H3_11n_960_P1P2_maxdet800_nop1Detect'
    # ------------------------------

    # pt="test_v8n_960_SL_maxdet800_SGD"
    # pt="test_v8n_960_SL_maxdet800_SGD_500e"
    # pt="test_v11n_960_P2_maxdet800_nbs128_SGD"
    # pt="test_v11x_960_SGD"

    version="best"
    weight=rf"runs/detect/{pt}/weights/{version}.pt"

    dataYaml=rf"test_paiShe_simData.yaml"  # 模拟生成的小目标测试数据集+实拍数据
    # dataYaml=rf"val_data_balloon_smallTargetV1.yaml"  # 验证数据集，包含删除的部分merged 数据
    # dataYaml=rf"data_balloon_smallTargetV1_delete_partmerged.yaml"  # 训练数据集
    # dataYaml=rf"data_balloon_smallTargetV3.yaml"  # 训练数据集

    save_name=rf'val_{pt}_{version}_conf{conf}'     # 测试数据保存名


    val(weight,dataYaml,save_name,conf)