from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
IMAGENET = ROOT / "weights" / "efficientnet_b0_imagenet.pth"
CHECKPOINT = ROOT / "weights" / "deepguard_effb0_sbi.pt"
INPUT = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build_model(imagenet=True):
    model = timm.create_model("efficientnet_b0", pretrained=False)
    if imagenet and IMAGENET.exists():
        model.load_state_dict(torch.load(IMAGENET, map_location="cpu"))
    model.reset_classifier(1)
    return model


def load_detector(path=CHECKPOINT):
    model = build_model(imagenet=False)
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt.get("meta", {})


def to_tensor(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, (INPUT, INPUT), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class GradCAM:
    def __init__(self, model):
        self.model = model
        model.conv_head.register_forward_hook(self._save_act)
        model.conv_head.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o):
        self.act = o

    def _save_grad(self, m, gi, go):
        self.grad = go[0]

    def __call__(self, x):
        self.model.zero_grad()
        logit = self.model(x)[:, 0]
        logit.sum().backward()
        w = self.grad.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach()
        lo, hi = cam.amin((1, 2), keepdim=True), cam.amax((1, 2), keepdim=True)
        return torch.sigmoid(logit).detach().numpy(), ((cam - lo) / (hi - lo + 1e-8)).numpy()


def overlay(bgr, cam, alpha=0.45):
    heat = cv2.applyColorMap((cv2.resize(cam, bgr.shape[1::-1]) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr, 1 - alpha, heat, alpha, 0)
