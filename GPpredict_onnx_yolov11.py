import os.path

import cv2
import numpy as np
import onnxruntime as ort
import time


class_names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
           'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
           'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
           'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
           'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
           'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
           'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
           'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',]

# class_names=['person','drone','balloon','target']
class_names=['balloon',]


class YOLOv8ONNX:
    def __init__(self, model_path,conf_threshold=0.25, iou_threshold=0.45,):
        self.ort_session = ort.InferenceSession(
            model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        # 参数设置
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # 获取模型输入信息
        self.model_input = self.ort_session.get_inputs()[0]
        # self.input_shape = (1, 3, 640, 640)  # 根据实际模型调整
        self.input_name = self.model_input.name
        self.input_shape = self.model_input.shape
        self.input_height, self.input_width = self.input_shape[2], self.input_shape[3]

        # 获取模型输出信息
        self.model_output = self.ort_session.get_outputs()[0]
        self.output_name = self.model_output.name
        self.output_shape = self.model_output.shape
    def letterbox(self, img, new_shape=(640, 640), color=(114, 114, 114)):
        """
        保持宽高比调整图像大小，并用灰色填充
        """
        # 获取原始尺寸
        shape = img.shape[:2]  # 当前形状 [高度, 宽度]

        # 计算缩放比例
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # 计算填充
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

        # 最小矩形填充
        dw /= 2
        dh /= 2

        # 调整大小
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        # 添加填充
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=color)

        return img

    def xywh2xyxy(self, boxes):
        """
        将(cx, cy, w, h)转换为(x1, y1, x2, y2)
        """
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2
        return np.column_stack([x1, y1, x2, y2])


    def non_max_suppression(self, boxes, scores, iou_threshold):
        """
        非极大值抑制
        """
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            intersection = w * h

            iou = intersection / (areas[i] + areas[order[1:]] - intersection)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return keep


    def rescale_coordinates(self, x1, y1, x2, y2):
        """
        将坐标从模型输入尺寸映射回原始图像尺寸
        """
        # 计算缩放比例
        scale = min(self.input_width / self.original_width, self.input_height / self.original_height)

        # 计算填充
        new_width = int(self.original_width * scale)
        new_height = int(self.original_height * scale)
        pad_x = (self.input_width - new_width) / 2
        pad_y = (self.input_height - new_height) / 2

        # 反向转换坐标
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        # 确保坐标在图像范围内
        x1 = max(0, min(x1, self.original_width))
        y1 = max(0, min(y1, self.original_height))
        x2 = max(0, min(x2, self.original_width))
        y2 = max(0, min(y2, self.original_height))

        return int(x1), int(y1), int(x2), int(y2)


    def draw_detections(self, image, detections, class_names=None):
        """
        在图像上绘制检测结果
        """
        output_image = image.copy()
        colors = [(0, 255, 0), (120, 255, 50), (255, 255, 0), (255, 0, 0), (255, 140, 0), ]  # 绿色

        for detection in detections:
            print("detection['bbox']:", detection['bbox'])
            x1, y1, x2, y2 = detection['bbox']
            score = detection['score']
            class_id = detection['class_id']

            # 绘制边界框
            color = colors[class_id % 5]
            cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)

            # 准备标签文本
            label = f"Class {class_id}: {score:.2f}"
            if class_names and class_id < len(class_names):
                label = f"{class_names[class_id]}: {score:.2f}"

            # 绘制标签背景
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.rectangle(output_image, (x1, y1 - text_height - 5), (x1 + text_width, y1), color, -1)

            # 绘制标签文本
            cv2.putText(output_image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        return output_image


    def preprocess(self, image):
        # 对比缩放图像
        self.original_height, self.original_width = image.shape[:2]
        input_img = self.letterbox(image, (self.input_width, self.input_height))

        # image = cv2.resize(image, (self.input_shape[3], self.input_shape[2]))
        input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
        input_img = input_img.astype(np.float32) / 255.0
        input_img = np.transpose(input_img, (2, 0, 1))
        return input_img[np.newaxis, ...]
    def postprocess(self, outputs):
        """
        后处理：解码输出并应用NMS
        """

        # YOLOv11输出格式: [batch,4 + num_classes, num_detections]
        # 其中前4个是bbox坐标(x_center, y_center, width, height)，第5个开始，后面是类别概率

        # 转换输出形状
        # predictions = np.squeeze(outputs) # 转置以便处理
        predictions = outputs.transpose(0,2,1 ) # 转置以便处理 （batch，8400，4+clsnum）

        # 获取置信度分数
        scores = np.max(predictions[..., 4:], axis=2)

        # 根据置信度阈值过滤
        keep = scores > self.conf_threshold
        predictions = predictions[keep, :]
        scores = scores[keep]

        if len(predictions) == 0:
            return []

        # 获取类别ID
        class_ids = np.argmax(predictions[:, 4:], axis=1)

        # 获取边界框 (cx, cy, w, h) -> (x1, y1, x2, y2)
        boxes = predictions[:, :4]
        boxes = self.xywh2xyxy(boxes)

        # 应用NMS
        indices = self.non_max_suppression(boxes, scores, self.iou_threshold)

        # 收集最终检测结果
        final_detections = []
        for idx in indices:
            if idx < len(boxes):
                x1, y1, x2, y2 = boxes[idx]
                score = scores[idx]
                class_id = class_ids[idx]

                # 将坐标映射回原始图像尺寸
                x1, y1, x2, y2 = self.rescale_coordinates(x1, y1, x2, y2)

                final_detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'score': float(score),
                    'class_id': int(class_id)
                })

        return final_detections

    def inference(self, image):
        """
        执行推理
        """
        # 预处理
        input_tensor = self.preprocess(image)

        # 推理
        # outputs = self.ort_session.run([self.output_name], {self.input_name: input_tensor})
        outputs = self.ort_session.run(None, {self.input_name: input_tensor})   # input_name:输入节点名称，input_tensor:模型的输入张量

        # 后处理
        detections = self.postprocess(outputs[0])

        return detections

#获得所有的图片路径
def get_paths(input_dir):
    img_suffix=(".jpg", ".jpeg", ".png")
    paths = []
    if os.path.isdir(input_dir):
        for filename in os.listdir(input_dir):
            if filename.endswith(img_suffix):
                paths.append(os.path.join(input_dir, filename))
    elif os.path.isfile(input_dir) and input_dir.endswith(img_suffix):
        paths.append(input_dir)
    return paths


if __name__ == '__main__':
    # 初始化推理器
    onnx=fr'G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12'
    onnx_file=fr'runs/detect/{onnx}/weights/best.onnx'     #yolo11n  微调模型

    detector = YOLOv8ONNX(onnx_file)

    # 输入
    input_dir=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-balloon/testdata_balloon/'
    #保存路径
    savedir = './runs/onnx_predict'
    os.makedirs(savedir, exist_ok=True)


    # 读取图片
    input_imgs = get_paths(input_dir)
    for input_img in input_imgs:
        image = cv2.imread(input_img)
        start_time = time.time()
        detections = detector.inference(image)
        inference_time = time.time() - start_time

        # 统计结果
        class_index = [obj['class_id'] for obj in detections]
        class_result = ''
        for index in set(class_index):
            total = sum(np.array(class_index) == index)
            class_result += fr'{class_names[index]}：{total}个, '

        print(input_img,f": 推理时间: {inference_time:.3f}秒,",end='\t',)
        print(f"检测到 {len(detections)}个目标：",class_result,)

        # 绘制检测结果
        output_image = detector.draw_detections(image, detections,class_names)

        # 显示结果
        cv2.imshow("Detection", output_image)
        cv2.waitKey(0)


        # 保存结果
        version=''
        if 'v8n' in onnx_file.lower():
            version='V8n_'
        elif 'v11n' in onnx_file.lower():
            version='V11n_'

        # 保存结果
        os.makedirs(savedir, exist_ok=True)
        savepath=os.path.join(savedir,version+os.path.basename(input_img))
        cv2.imwrite(savepath, output_image)
        print('推理结果保存在：',savepath)
    cv2.destroyAllWindows()