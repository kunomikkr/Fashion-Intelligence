"""预训练推理：两个课程模型，另提供可选的服装细分类。"""
import torch
from torch.nn.functional import interpolate
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights)
from torchvision.models.segmentation import (
    deeplabv3_resnet50, DeepLabV3_ResNet50_Weights)


class Detector:
    def __init__(self, device):
        self.device = device
        w = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        self.categories = w.meta["categories"]
        self.prepare = w.transforms()
        self.net = fasterrcnn_resnet50_fpn(weights=w).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image, threshold):
        result = self.net([self.prepare(image).to(self.device)])[0]
        keep = {"person", "handbag", "backpack", "tie", "umbrella", "suitcase"}
        rows = []
        for box, label, score in zip(result["boxes"].tolist(),
                                     result["labels"].tolist(),
                                     result["scores"].tolist()):
            name = self.categories[label]
            if score >= threshold and name in keep:
                rows.append(dict(label=name, score=score, box=box))
        return rows


def classify_pixels(logits, image):
    # 先插值恢复原图高宽，再为每个像素选择得分最高的类别。
    scores = interpolate(logits, size=(image.height, image.width),
                         mode="bilinear", align_corners=False)
    return scores.argmax(1)[0].byte().cpu().numpy()


class HumanParser:
    def __init__(self, device):
        self.device = device
        w = DeepLabV3_ResNet50_Weights.DEFAULT
        self.person = w.meta["categories"].index("person")
        self.prepare = w.transforms()
        self.net = deeplabv3_resnet50(weights=w).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        batch = self.prepare(image).unsqueeze(0).to(self.device)
        labels = classify_pixels(self.net(batch)["out"], image)
        return (labels == self.person).astype("uint8"), {1: "person"}


class ClothesParser:
    """扩展实验：独立输出衣物，不替代 DeepLabV3。"""
    def __init__(self, device):
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        repo = "mattmdjaga/segformer_b2_clothes"
        self.device = device
        self.prepare = SegformerImageProcessor.from_pretrained(repo)
        self.net = SegformerForSemanticSegmentation.from_pretrained(repo).to(device).eval()

    @torch.inference_mode()
    def __call__(self, image):
        batch = self.prepare(images=image, return_tensors="pt").to(self.device)
        labels = classify_pixels(self.net(**batch).logits, image)
        names = {int(k): v for k, v in self.net.config.id2label.items()
                 if int(k) in (1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17)}
        import numpy as np
        labels[~np.isin(labels, list(names))] = 0
        return labels, names
