from ultralytics import YOLO




def export_onnx(weight,imgsz,name,batch):
    # 加载一个预训练的 YOLO11n 模型
    # 返回导出模型的路径
    model = YOLO(weight)
    save_path = model.export(format="onnx",
                             imgsz=imgsz,
                             name=name,
                             batch=batch,
                             )

    print("Exporting onnx model to :{}".format(save_path))


# 将模型导出为 TensorRT 格式
# def export_trt(weight,imgsz,name,batch):
#
#     model=YOLO(weight)
#     model.export(
#         format="engine",
#         imgsz=imgsz,
#         quantize=16,  # 16:FP16； 8：INT8，需要校准指定参数： fraction
#         dynamic=False, # True时，引擎接受1~batch的批次大小，32像素~imgsz*2的图像尺寸；旧GPU的最小值会更高
#     )   simplify=True,  #使用onnxslim简化模型图，提升性能和兼容
#
#
#
#     import tensorrt as trt
#
#     # 创建 TensorRT 构建器和网络定义
#     builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
#     network = builder.create_network()
#
#     # 解析 ONNX 模型
#     parser = trt.OnnxParser(network, trt.Logger(trt.Logger.WARNING))
#     with open(onnx_file, 'rb') as f:
#         parser.parse(f.read())
#
#     # 配置构建器参数
#     builder.max_batch_size = 1
#     builder.max_workspace_size = 1 << 30  # 1GB
#
#     # 构建 TensorRT 引擎
#     engine = builder.build_cuda_engine(network)
#
#     # 将引擎保存到文件
#     with open(engine_file, 'wb') as f:
#         f.write(engine.serialize())



if __name__ == '__main__':

    pt="G1_v11n_960_SL_maxdet800_SGD_C3K2DCB_SPD12"
    # pt="test-nwd"
    weight=rf"runs/detect/{pt}/weights/best.pt"
    imgsz=960
    batch=1
    export_onnx(weight,
                imgsz=imgsz,
                name=fr"{pt}_{imgsz}_{batch}batch",
                batch=batch,
            )


    # onnx_file = "./weights/yolo11m_test.onnx"  # 替换为你的 ONNX 模型文件路径
    # file_name = os.path.basename(onnx_file).split(".")[0]
    # onnx_file = onnx_file.replace(file_name, file_name + "_Mul")
    #
    # file_name = os.path.basename(onnx_file).split(".")[0]
    # onnx_save_file = onnx_file.replace(file_name, file_name + "_Unsqueeze")
