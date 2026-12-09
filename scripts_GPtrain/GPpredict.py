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
    pt="A0_11n_300e_960"





    weight=f"runs/{pt}/weights/best.pt"    #训练好的YOLO11模型
    weight=f"runs/detect/{pt}/weights/best.pt"    #训练好的YOLO11模型

    # weight=fr'weights/yolo11n.pt'
    # phone 原始图
    input_dir='/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/test_data/baollone_phone1023/images'


    # <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    if "best" not in pt and "last" not in pt:
        version=os.path.basename(pt).split(".")[0]
    # outdir_name=fr"{pt}_{input_dir.split('/')[-3]}_{imgsz}_conf{conf}"
    outdir_name=fr"{pt}_bus_{imgsz}_conf{conf}"
    predict(input_dir, outdir_name,weight,conf,imgsz)
