"""Compare PyTorch et ONNX sur la même image. Écart attendu : inférieur à 0,01 (1 point de pourcentage).
Usage : python verify_onnx.py best_model.pth pneumonie_resnet18_v1.onnx chemin/radio.jpg
(pip install onnxruntime pillow torch torchvision)
"""
import sys
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from export_onnx import charger

pth, onnx_path, image_path = sys.argv[1], sys.argv[2], sys.argv[3]
img = Image.open(image_path).convert("RGB").resize((224, 224), Image.BILINEAR)
x = (np.asarray(img).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]

with torch.no_grad():
    p_torch = charger(pth)(torch.from_numpy(x)).numpy()[0]
p_onnx = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0][0]

print("PyTorch [NORMAL, PNEUMONIA] :", np.round(p_torch, 4))
print("ONNX    [NORMAL, PNEUMONIA] :", np.round(p_onnx, 4))
print("écart maximal :", float(np.abs(p_torch - p_onnx).max()))
