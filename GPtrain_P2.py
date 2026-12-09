from time import sleep
import os
import json
import torch

import subprocess,sys

from Cython.Compiler import DebugFlags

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
def distillation_train():
    teacher_version = "G2_v11x_960_P2_maxdet800_nbs128_SGD"
    teacher_model = fr'./runs/detect/{teacher_version}/weights/best.pt'
    student_model="cfg_yolo11n-p2.yaml"
    model=YOLO(student_model)
    model.train(
        name='G2_v11x_960_P2_maxdet800_nbs128_SGD_distill6',


        data='data_balloon_smallTargetV1_delete_partmerged.yaml',
        distill_model=teacher_model,     #教师模型
        dis=6.0,     # 蒸馏损失相对权重，越大越贴近教师特征，越小越偏重真实标签。训练时总损失 ≈ 检测损失（box/cls/dfl…） + 蒸馏损失
        epochs=300,  # 训练周期数
        batch=32,
        imgsz=960,  # 训练图像尺寸
        device=7,  # 运行设备（例如 'cpu', 0, [0,1,2,3]）
        workers=8,
        max_det=800,
        exist_ok=True,
        patience=100,
    )


def train():
    # 指定预训练权重模型
    pre_model = 'weights/yolo11n.pt'
    # pre_model = 'runs/detect/G3_v11n_960_P2P1_maxdet800_noP1detect_SGD/weights/best.pt'

    # model = YOLO("cfg_yolo11n-p2.yaml")  # build a new model from YAML
    # model = YOLO("cfg_yolo11n-p2p1.yaml")  # build a new model from YAML
    model = YOLO("cfg_yolo11n-p2p1-noP1detect.yaml")  # build a new model from YAML
    # model = YOLO("cfg_yolo11n-p2p1-nop2p1Detect.yaml")  # build a new model from YAML

    # pre_model = 'weights/yolo11x.pt'
    # model = YOLO("cfg_yolo11x-p2.yaml")  # build a new model from YAML


    model = model.load(pre_model)  # build from YAML and transfer weights


    # 训练
    model.train(
        # name='G2_v11n_960_P2_maxdet800_nbs128_SGD',
        # name='G2_v11x_960_P2_maxdet800_nbs128_SGD',
        # name='G2_v11n_960_P2_maxdet800_nbs128_SGD_noArgu',
        # name='G3_v11n_960_P2P1_maxdet800_nbs128_SGD',
        # name='G3_v11n_960_P2P1_maxdet800_noP1detect_SGD',
        # name='G3_v11n_960_P2P1_maxdet800_nop2p1Detect_SGD_bns128',
        # name='G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_HardSwish',
        name='G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_ReLU',
        # name='G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_LeakyReLU',
        # name='G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_Identity',

        #---------------V3 数据训练-----------------
        # name='H3_11n_960_P1P2_maxdet800_nop1Detect',
        # name='H3_11n_960_maxdet800_nop2p1Detect',



        #--------------------------------
        # name="test_v11n_960_P2_maxdet800_nbs128_SGD",
        # name="test_v11n_960_P2_maxdet800_nbs128_SGD_500e",

        data='data_balloon_smallTargetV1_delete_partmerged.yaml',  #
        # data='data_balloon_smallTargetV3.yaml',  #
        # data='test_data_balloon_smallTargetV1_delete_partmerged.yaml',  #
        epochs=300,  # 训练周期数
        batch=128,
        imgsz=960,  # 训练图像尺寸
        device=3,  # 运行设备（例如 'cpu', 0, [0,1,2,3]）
        workers=8,
        max_det=800,
        exist_ok=True,
        patience=100,
        # verbose=True,   #打印模型详细信息
        # #===================== 优化器 ===============
        optimizer="SGD",  # 'SGD', 'Adam', 'AdamW', 'NAdam', 'RAdam', 'RMSProp'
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
        # close_mosaic=0,
        # mosaic=0,
        # erasing=0,
        # hsv_v=0.5,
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
nohup python GPtrain_P2.py >runs/detect/G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_ReLU.log 2>&1 &
tail -n 100 runs/detect/G3_v11n_960_P2P1_maxdet800_noP1detect_SGD_nbs128_ReLU.log -f

ps aux | grep GPtrain_P2.py|awk '{print $2}'|xargs kill -9
mlflow server --backend-store-uri runs/mlflow --host 172.20.20.202 --port 5001 --allowed-hosts --cors-allowed-origins
'''



def main():
    config()

    # 模型训练
    train()

    #蒸馏
    # distillation_train()

    # *************训练中断，继续训练**************
    version = ""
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
