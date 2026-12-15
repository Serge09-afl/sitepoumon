"""Exporte best_model.pth au format ONNX avec PyTorch (à utiliser si vous réentraînez le modèle).
NB : ce script n'a pas pu être exécuté dans l'environnement où le site a été préparé (PyTorch absent).
Après l'export, lancez verify_onnx.py pour comparer les deux modèles.
Usage : python export_onnx.py best_model.pth pneumonie_resnet18_v1.onnx
"""
import sys
import torch
import torch.nn as nn
from torchvision import models


class ModeleComplet(nn.Module):
    """Normalisation ImageNet + ResNet18 + softmax, pour que le navigateur n'ait qu'à fournir des pixels 0..1."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return torch.softmax(self.base((x - self.mean) / self.std), dim=1)


def charger(chemin):
    resnet = models.resnet18(weights=None)
    resnet.fc = nn.Sequential(
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.4),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 2),
    )
    resnet.load_state_dict(torch.load(chemin, map_location="cpu"))
    return ModeleComplet(resnet).eval()


if __name__ == "__main__":
    pth, sortie = sys.argv[1], sys.argv[2]
    modele = charger(pth)
    exemple = torch.rand(1, 3, 224, 224)
    options = dict(input_names=["image"], output_names=["probabilities"], opset_version=17)
    try:
        torch.onnx.export(modele, exemple, sortie, dynamo=False, **options)
    except TypeError:  # anciennes versions de PyTorch sans l'argument dynamo
        torch.onnx.export(modele, exemple, sortie, **options)
    print("écrit :", sortie)
