from ultralytics import YOLO

"""**kwargs (Dict): Arbitrary keyword arguments to customize the export process. These are combined with
                the model's overrides and method defaults. Common arguments include:
                format (str): Export format (e.g., 'onnx', 'engine', 'coreml').
                half (bool): Export model in half-precision.
                int8 (bool): Export model in int8 precision.
                device (str): Device to run the export on.
                workspace (int): Maximum memory workspace size for TensorRT engines.
                nms (bool): Add Non-Maximum Suppression (NMS) module to model.
                simplify (bool): Simplify ONNX model.
"""




def export_onnx_rknn(mdoel,batch,name="rk3588"):

    # Load the YOLO11 model
    model = YOLO(mdoel)

    # Export the model to RKNN format
    # 'name' can be one of rk3588, rk3576, rk3566, rk3568, rk3562, rv1103, rv1106, rv1103b, rv1106b, rk2118
    model.export(format="rknn",
                 name=name,     ## 'name' can be one of rk3588, rk3576, rk3566, rk3568, rk3562, rv1103, rv1106, rv1103b, rv1106b, rk2118
                 batch=batch,
                 # imgsz=(960,576),  #2526_RGBship
                 imgsz=(640,512),   #2526_IRship
                 # version=16,
                 # opset_version=16,    #默认12，12不支持aten::grid_sampler，在engine/exporter.py的415行修改  opset_version的版本
                 )  # creates '/yolo11n_rknn_model'= rknn_model("https://ultralytics.com/images/bus.jpg")



if __name__ == "__main__":

    #查看onnx和torch最高能支持的opset版本
    from onnx import version,IR_VERSION
    from onnx.defs import onnx_opset_version
    print(fr"ONNX.__ version__:  {version.version!r},opset={onnx_opset_version()},IR_VERSION: {IR_VERSION}")

    import torch
    print("torch version: ", torch.__version__)


    model=r"runs/detect/2526_RGBship/D0_11n_960_300e/weights/best.pt"
    model=r"./runs/detect/2526_IRship/D1_11n_640_128b_300e_SGD_ir/weights/best.pt"
    model=r"weights/yolo11n.pt"

    batch=1

    export_onnx_rknn(mdoel=model,batch=batch)