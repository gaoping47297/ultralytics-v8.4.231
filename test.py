from ultralytics import YOLO
import thop, torch

model = YOLO("cfg_yolo11n_spd23.yaml").model.eval()
im = torch.zeros(1, 3, 960, 960)
print(thop.profile(model, inputs=[im], verbose=True))