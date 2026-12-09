import os

from ultralytics import YOLO
from typing import List,AnyStr

#遍历文件夹获取所有的jpg路径
def getPaths(dirs,allPaths=[])->List[AnyStr]:
    image_suffix=('.jpg','.jpeg','.png',".mp4")

    if os.path.isdir(dirs):    #路径为文件夹时
        filenames= os.listdir(dirs)
        for filename in filenames:
            file_path=os.path.join(dirs, filename)
            while os.path.isdir(file_path) and len(os.listdir(file_path))>0:
                getPaths(file_path,allPaths)
            if file_path.endswith(image_suffix):
                allPaths.append(file_path)
    elif os.path.isfile(dirs) and dirs.endswith(image_suffix):   #文件的路径，且后缀是指定的格式
        allPaths.append(dirs)
    else:
        print("No such file or directory")
    return allPaths

def predict(input_dir, outdir_name,pt,conf=0.25,imgsz=640):
    model=YOLO(pt)
    model.eval()
    results=model.predict(source=input_dir,
          name=f"{outdir_name}",
          imgsz=imgsz,
          device=4,
          conf=conf,
          iou=0.45,
          save=True,
          line_width=1,
          show_labels=True,
          show_conf=True,
          save_txt=True,
          project="../predict",
          # classes=[0,]
          stream=True,
          # visualize=True,  # 保存 LayerCAM 热力图
          # batch=1,
          )

    for _ in results:  # 必须消费 generator，推理才会执行
        pass

'''
python GPpredict.py
'''

if __name__ == '__main__':
    imgsz=1920*2
    conf=0.005
    # pt="k0_640_11n_wiou"    #效果差
    pt="A0_11n_300e_960"
    # pt="A0_11n_960_minsd4"
    pt="A1_11n_960_300e_P2"
    pt="B0_11n_300e_960"
    # pt="B1_11n_960_300e_P2_nwd"
    # pt='C0_11n_300e_960'
    pt='C0_11n_300e_960_SGD'
    # pt='C0_11n_300e_960_SGD_closemosaic0'
    # pt='C0_26n_960'
    # pt='C1_11n_960_300e_P2_SGD'

    # pt='D0_11n_960_300e_SGD'
    # pt='D0_11n_960_300e_SGD_mosaic0'
    # pt='D1_v8n_960_SL_300e_SGD_spd'
    # pt='D10_11n_960'
    # pt='D10_11n_960_minsd5_SGD'
    # pt='D10_11s_960_minsd5_SGD'
    # pt="D10_11n_960"
    pt="D10_11n_960_newUltral_maxdet800_nbs128"
    pt="D10_11n_960_newUltral_maxdet800_nbs128_orignal"
    pt="D10_11n_960_newUltral_maxdet800_nbs64_partmerged"
    pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12"
    pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12_noNegative"
    pt="G2_v11n_960_P2_maxdet800_nbs128_SGD"
    pt="G3_v11n_960_P2P1_maxdet800_noP1detect_SGD"

    pt="H0_11x_960_maxdet800"
    # pt="H3_11n_960_P1P2_maxdet800_nop1Detect"

    #------------------------测试 ----------
    # pt='test_11n_960_minsd5_SGD'
    # pt='test_11n_960_minsd5_SGD_maxdet700'
    # pt='test_11n_960_minsd5_SGD_maxdet'
    # pt="test_v8n_960_SL_maxdet800_SGD"




    weight=f"runs/{pt}/weights/best.pt"    #训练好的YOLO11模型
    weight=f"runs/detect/{pt}/weights/best.pt"    #训练好的YOLO11模型

    # weight=fr'weights/yolo11n.pt'
    # phone 原始图
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/images'
    # input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/video'
    # input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/video_images/'

    input_dir=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/testdata_balloon/'
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/20261201_YunTai/'
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/20261201_YunTai/frame_0000000410.jpg'
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/balloon20261130_pingShan/images/1号无人机_11_28_15_11_42_f002250.jpg'
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/balloon20261130_pingShan/images/'
    input_dir='/home/gaoping/workspace/2681(2526_continu)/images/'
    input_dir='/home/gaoping/workspace/2681(2526_continu)/project-balloon/srcimages/'
    # 背景图上的小目标



    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    if "best" not in pt and "last" not in pt:
        version=os.path.basename(pt).split(".")[0]
    # outdir_name=fr"{pt}_{input_dir.split('/')[-3]}_{imgsz}_conf{conf}"
    outdir_name=fr"{pt}_bus_{imgsz}_conf{conf}"
    predict(input_dir, outdir_name,weight,conf,imgsz)
