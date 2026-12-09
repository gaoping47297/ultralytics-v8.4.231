# 目前到为onnx模型时，会报错：Exporting the operator 'aten::fft_fft2' to ONNX opset version 17 is not supported

from ultralytics import RTDETR


def export_onnx(path,imgsz,name,batch):
    # 加载一个预训练的 YOLO11n 模型
    # 返回导出模型的路径
    model = RTDETR(path)
    save_path = model.export(format="onnx",
                             imgsz=imgsz,
                             name=name,
                             batch=batch,
                             opset=19,
                             )

    print("Exporting onnx model to :{}".format(save_path))

if __name__ == '__main__':

    pt="uavdetr_r18-2"
    # pt="test-nwd"
    weight=rf"runs/detect/{pt}/weights/best.pt"
    imgsz=640
    batch=1
    export_onnx(weight,
                imgsz=imgsz,
                name=fr"{pt}_{imgsz}_{batch}batch",
                batch=batch,
            )
