from time import sleep
import os
import json
import torch

import subprocess,sys
from ultralytics import YOLO

def config():
    # 工程根 = 本脚本所在目录（与 cwd、用户名无关）
    from pathlib import Path
    ROOT = Path(__file__).resolve().parent
    os.chdir(ROOT)  # 保证相对路径、./runs 一致
    # MLflow 强制落到当前工程
    mlflow_uri = (ROOT / "runs" / "mlflow").as_uri()  # file:///...
    # 或: mlflow_uri = str(ROOT / "runs" / "mlflow")
    os.environ["MLFLOW_TRACKING_URI"] = mlflow_uri
    # 覆盖 Ultralytics 全局 settings 里写死的绝对路径
    from ultralytics.utils import SETTINGS
    SETTINGS.update({
        "runs_dir": str(ROOT / "runs"),
        "weights_dir": str(ROOT / "weights"),
        # datasets 若在工程外一层，可按实际改：
        # "datasets_dir": str(ROOT.parent / "datasets"),
    })

#接着last.pt,中断后继续训练
def resum_train(pt):
    model=YOLO(pt)
    model.train(resume=True,
                # patience=130,
                # workers=0,
                cache=True,
                # batch=64,
                )

def train():
    # 指定预训练权重模型
    # pre_model='weights/yolo11s.pt'
    # model = YOLO("cfg_yolo11s.yaml")  # build a new model from YAML

    pre_model='weights/yolo11n.pt'
    model = YOLO("cfg_yolo11n.yaml")  # build a new model from YAML

    # pre_model='weights/yolo11x.pt'
    # model = YOLO("cfg_yolo11x.yaml")  # build a new model from YAML


    model = model.load(pre_model)  # build from YAML and transfer weights


    # 训练
    model.train(

        # name='D10_11n_960_newUltral_maxdet800_nbs128',
        # name='D10_11n_960_newUltral_maxdet800_nbs128_orignal',
        # name='D10_11n_960_newUltral_maxdet800_nbs64_partmerged',
        # name='D10_11s_960_newUltral_maxdet800_nbs64_partmerged',
        # name='D10_11n_960_newUltral_maxdet800_nbs64_partmerged_depth',

        # name='H0_11n_960_maxdet800',
        # name='H0_11n_960_maxdet800_nbs128_multi025',
        name='H0_11n_960_maxdet800_nbs128_close40',
        # name='H0_11x_960_maxdet800',

        # name='test_v11n_960_SGD_500e',
        # name='test_v11x_960',

        # ==========--------------------

        # data='data_balloon_smallTargetV1.yaml',  #
        # data='data_balloon_smallTargetV1_orignal.yaml',  #
        # data='data_balloon_smallTargetV1_delete_partmerged.yaml',  #
        # data='test_data_balloon_smallTargetV1_delete_partmerged.yaml',  #
        data='data_balloon_smallTargetV3.yaml',  #
        epochs=300,  # 训练周期数
        batch=64,
        imgsz=960,  # 训练图像尺寸
        device=7,  # 运行设备（例如 'cpu', 0, [0,1,2,3]）
        workers=8,
        max_det=800,
        exist_ok=True,
        patience=0,
        # multi_scale=0.25,    # [imgsz*(1-multi_scale), imgsz*(1+multi_scale)]
        # #===================== 优化器 ===============
        # optimizer="SGD",  # 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'
        # lr0=0.01,
        # lrf=0.01,
        # momentum=0.937,
        # weight_decay=0.0005,

        # optimizer="AdamW",  # 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'
        # lr0=0.001,
        # momentum=0.9,

        # cache=True,

        # amp=False,
        # freeze=8,
        # pretrained=False,
        # #===================== 数据增强 ===============
        close_mosaic=40,
        # mosaic=,
        # erasing=0,
        # scale=0,
        # min_box_side=5,   #基于最小边过滤标签
        # min_box_area=20,  #于面积过滤标签
        # ===================== loss配置===============
        # iou_type='simd',    #iou / giou / diou / ciou / eiou / siou / wiou / nwd / ned / piou / piou2 / simd
        # simd_ciou_ratio=0.3,  # simd loss中，ciou的权重
        # tal_topk=15,
        # tal_metric='simd',
        # wiou_beta=0.5,
        nbs=128

    )

'''
nohup  python GPtrain_YOLO11.py >runs/detect/H0_11n_960_maxdet800_nbs128_close40.log 2>&1 &
tail -n 100 runs/detect/H0_11n_960_maxdet800_nbs128_close40.log -f

mlflow server --backend-store-uri runs/mlflow --host 172.20.20.202 --port 5001 --allowed-hosts --cors-allowed-origins
'''



def main():
    config()
    # 模型训练
    train()

    # *************训练中断，继续训练**************
    version = "B1_s_200_5heads"
    ptPath = fr'./runs/predict/{version}/weights/last.pt'
    # resum_train(ptPath)



if __name__ == '__main__':

   main()


   '''
    task=detect, mode=train, model=yolo11n.yaml, data=ultralytics/cfg/datasets/0GP_person.yaml, epochs=150, time=None, 
    patience=100, batch=16, imgsz=640, save=True, save_period=-1, cache=False, device=0, workers=8, project=None, name=train,
     exist_ok=False, pretrained=yolo11n.pt, optimizer=auto, verbose=True, seed=0, deterministic=True, single_cls=False,
      rect=False, cos_lr=False, close_mosaic=10, resume=False, amp=True, fraction=1.0, profile=False, freeze=None, multi_scale=False, 
      overlap_mask=True, mask_ratio=4, dropout=0.0, val=True, split=val, save_json=False, conf=None, iou=0.7, max_det=300, 
      half=False, dnn=False, plots=True, source=None, vid_stride=1, stream_buffer=False, visualize=False, augment=False, 
      agnostic_nms=False, classes=None, retina_masks=False, embed=None, show=False, save_frames=False, save_txt=False, 
      save_conf=False, save_crop=False, show_labels=True, show_conf=True, show_boxes=True, line_width=None, format=torchscript,
       keras=False, optimize=False, int8=False, dynamic=False, simplify=True, opset=None, workspace=None, nms=False, lr0=0.01, 
       lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, box=7.5, 
       cls=0.5, dfl=1.5, pose=12.0, kobj=1.0, nbs=64, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5, 
       shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, bgr=0.0, mosaic=1.0, mixup=0.0, copy_paste=0.0, copy_paste_mode=flip,
       auto_augment=randaugment, erasing=0.4, cfg=None, tracker=botsort.yaml, save_dir=runs/detect'''
