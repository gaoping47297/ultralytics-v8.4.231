import os
import torch
import cv2
import xml.etree.ElementTree as ET
from pathlib import Path
from ultralytics import YOLO
from typing import List,AnyStr
from logging import getLogger
logger = getLogger(__name__)
image_suffix = ('.jpg', '.jpeg', '.png', ".bmp", ".tif", ".tiff")
video_suffix = ('.mp4', '.avi',)
def getPaths(dirs,filePaths:list=[])->List[AnyStr]:

    if os.path.isdir(dirs):
        filenames=[name for name in os.listdir(dirs) if name.lower().endswith(image_suffix+video_suffix)]
        for filename in filenames:
            filepath=os.path.join(dirs,filename)
            if os.path.isdir(filepath):
                getPaths(filenames)
                continue
            filePaths.append(filepath)
    elif os.path.isfile(dirs):
        filePaths.append(dirs)
    else:
        print("No such file or directory")
    return filePaths

def save_voc_annotation(image_path, detections, output_dir,model,conf_save,save_cls=None,is_save=False):
    """
    将检测结果保存为VOC格式的XML文件
    :param image_path: 图片路径
    :param detections: 检测结果
    :param output_dir: 输出文件夹
    model:模型文件
    """
    # 获取图片的大小
    img = cv2.imread(image_path)
    height, width, _ = img.shape


    # 创建XML结构
    annotation = ET.Element("annotation")

    filename = Path(image_path).name
    ET.SubElement(annotation, "filename").text = filename

    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = str(3)  # 假设是彩色图像

    # 遍历检测结果
    for xyxy, conf, cls in zip(detections.xyxy,detections.conf,detections.cls):

        # 获取类别名
        cls_name = model.names[int(cls)]
        #如果指定了保存类别，只保存指定类别的标签，否则全部类别的标签
        if save_cls is not None and cls_name not in save_cls :
            continue
        # 对标签进行置信度阈值过滤
        if conf > conf_save:
            is_save=True



            # 创建对象标签
            obj = ET.SubElement(annotation, "object")
            ET.SubElement(obj, "name").text = cls_name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = "0"
            ET.SubElement(obj, "difficult").text = "0"

            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(int(xyxy[0]))
            ET.SubElement(bndbox, "ymin").text = str(int(xyxy[1]))
            ET.SubElement(bndbox, "xmax").text = str(int(xyxy[2]))
            ET.SubElement(bndbox, "ymax").text = str(int(xyxy[3]))

    #没检测到指定的类别，不保存对应的xml标签文件
    if is_save:

        # 使用minidom来格式化XML
        xml_str = ET.tostring(annotation, 'utf-8')  # 转换成字节流
        from xml.dom import minidom
        parsed_xml = minidom.parseString(xml_str)  # 解析字节流为DOM对象
        pretty_xml_str = parsed_xml.toprettyxml(indent="    ")  # 格式化XML，使用四个空格缩进

        # 保存为XML文件
        output_path = Path(output_dir) / (filename.replace('.jpg', '.xml').replace('.png', '.xml'))
        # tree = ET.ElementTree(pretty_xml_str)
        # tree.write(output_path)
        with open(output_path, 'w') as f:
            f.write(pretty_xml_str)



def load_model(model_path):
    # 加载一个预训练的 YOLO11n 模型
    model = YOLO(model_path)
    logger.info(f'load model: {model_path}')
    return model

def plot_label(img,boxes,classes,scores,class_names):

    colors=[(0,123,255),(255,31,120,),(150,11,0),(100,0,0),(50,0,0),(0,255,0),(0,150,0),(255,150,0)    ]
    for box,cls,score in zip(boxes,classes,scores):

        # if int(cls)==0:
        #     cls=1
        # elif int(cls)==5:
        #     cls=1

        x1,y1,x2,y2=map(int,box)
        cv2.rectangle(img,(x1,y1),(x2,y2),colors[int(cls)%7],1,lineType=cv2.LINE_AA)
        # cv2.putText(img,f"{class_names[int(cls)]}:{score:.2f}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,colors[int(cls)%7],2)
        cv2.putText(img,f"{class_names[int(cls)]}",(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.5,colors[int(cls)%7],1,lineType=cv2.LINE_AA)


        # f"{class_names[int(cls)]}:{score:.2f}"
        # label=f"{int(cls)}"
        #
        # if y1-10-25>0:
        #     cv2.putText(img,label,(x1,y1-10),cv2.FONT_ITALIC,0.8,colors[int(cls)%7],1,lineType=cv2.LINE_AA)
        # else:
        #     cv2.putText(img, label, (x1, y1 +5+25), cv2.FONT_ITALIC, 0.8,
        #                 colors[int(cls) % 7], 1, lineType=cv2.LINE_AA)
    return img


def infer_and_save(image_paths:str, output_dir:str,weight:str,imgsz,conf,save_cls)->None:

    model = load_model(weight)
    img_paths = getPaths(image_paths)
    count=0
    for image_path in img_paths:
        if image_path.endswith(image_suffix):
            count+=1

            # 对图像进行推理
            img = cv2.imread(image_path)  # 读取图片
            results = model(img,
                            iou=0.45,
                            conf=conf,
                            imgsz=imgsz,

                            )  # 推理

            # 提取检测结果
            detections = results[0].boxes  # 获取预测框的结果，包含坐标和类别

            #只保留指定类别的
            detections=detections[detections.cls.cpu().numpy()==0]


            # 保存为VOC格式的XML文件
            save_voc_annotation(image_path, detections, output_dir,model,conf,save_cls=save_cls)

            # 绘制标签、框
            img_ploted=plot_label(img,detections.xyxy,detections.cls,detections.conf,model.names)
            img_save=os.path.join(output_dir,os.path.basename(image_path))
            cv2.imwrite(img_save,img_ploted)


        elif image_path.endswith(video_suffix):
            cap = cv2.VideoCapture(image_path)

            # 获取视频参数
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # 设置输出视频编码器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_save = os.path.join(output_dir, os.path.basename(image_path))
            out = cv2.VideoWriter(video_save, fourcc, fps, (width, height))
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 模型推理
                results = model(frame,
                                iou=0.45,
                                conf=conf,
                                imgsz=imgsz,
                                )  # 推理

                # 提取检测结果
                detections = results[0].boxes  # 获取预测框的结果，包含坐标和类别
                # 绘制标签、框
                img_ploted = plot_label(frame, detections.xyxy, detections.cls, detections.conf, model.names)
                out.write(img_ploted)
                count += 1
            # 释放资源
            cap.release()
            out.release()
        cv2.destroyAllWindows()
    # print(f"Annotation saved for {output_dir}")
    logger.info(f'Annotation saved in: {output_dir}, total images: {count}')

def main():
    vision = "A0_640_newData"
    vision = "C0_11s_960"
    pt = f"runs/detect/{vision}/weights/best.pt"  # 训练好的YOLO11模型
    imgsz = 960
    conf = 0.2
    save_cls = None  # 指定保存的类别，无 则保存所有

    input_dir = r'/home/gaoping/0workspace/01project/CSY2472/project_person_target_balloon/video20260320_images/182801'
    input_dir = r'/home/gaoping/0workspace/01project/CSY2472/project_person_target_balloon/datasets_ok20260313/person_OK/train/images'
    output_dir = fr'runs/detect_withlabel/{vision}_{os.path.basename(input_dir)}_{imgsz}_conf{conf}'
    output_dir = fr'runs/detect_withlabel/{vision}_person_OK_train_{imgsz}_conf{conf}'

    os.makedirs(output_dir, exist_ok=True)
    infer_and_save(input_dir, output_dir, pt, imgsz, conf, save_cls)


if __name__ == '__main__':
    main()