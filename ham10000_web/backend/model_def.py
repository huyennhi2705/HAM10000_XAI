"""Kiến trúc mô hình đa phương thức: giống hệt CELL 12 của notebook huấn luyện."""
import torch
import torch.nn as nn
import timm

BACKBONES = {
    "ResNet50": "resnet50",
    "EfficientNetB0": "efficientnet_b0",
    "ConvNeXtTiny": "convnext_tiny",
    "MobileNetV3Large": "mobilenetv3_large_100",
}
EXPERIMENTS = {
    "image_only": (False, False),
    "image_metadata": (True, False),
    "image_color": (False, True),
    "image_metadata_color": (True, True),
}
NUM_METADATA_FEATURES = 5
NUM_COLOR_FEATURES = 90
NUM_CLASSES = 7


class HAM10000MultimodalModel(nn.Module):
    def __init__(self, backbone_name, use_metadata=False, use_color=False, dropout=0.35, pretrained=False):
        super().__init__()
        self.use_metadata = use_metadata
        self.use_color = use_color
        self.backbone = timm.create_model(BACKBONES[backbone_name], pretrained=pretrained,
                                          num_classes=0, global_pool="avg")
        with torch.no_grad():
            was_training = self.backbone.training
            self.backbone.eval()
            image_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[1]
            self.backbone.train(was_training)
        fusion_dim = image_dim
        if use_metadata:
            self.metadata_branch = nn.Sequential(
                nn.Linear(NUM_METADATA_FEATURES, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(64, 32), nn.ReLU())
            fusion_dim += 32
        if use_color:
            self.color_branch = nn.Sequential(
                nn.Linear(NUM_COLOR_FEATURES, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(128, 64), nn.ReLU())
            fusion_dim += 64
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES))

    def encode_image(self, image):
        return self.backbone.forward_features(image)

    def forward(self, image, metadata=None, color=None):
        return self.classify_features(self.encode_image(image), metadata, color)

    def classify_features(self, feature_map, metadata=None, color=None):
        feats = [self.backbone.forward_head(feature_map, pre_logits=True)]
        if self.use_metadata:
            feats.append(self.metadata_branch(metadata))
        if self.use_color:
            feats.append(self.color_branch(color))
        return self.classifier(torch.cat(feats, dim=1))
