import torch
import torch.nn as nn
import torchvision.models as models


class FootClassifier(nn.Module):
    """
    MobileNetV3-Small binary classifier for thermal foot images.

    Pre-trained on ImageNet. The classifier head is replaced with a single
    output neuron for BCEWithLogitsLoss.

    Training strategy:
      Phase A (head-only):  freeze_backbone=True,  lr=1e-3,  10 epochs
      Phase B (fine-tune):  freeze_backbone=False,  lr=1e-5,  20 epochs
    """

    def __init__(self, freeze_backbone=True):
        super().__init__()
        self.backbone = models.mobilenet_v3_small(weights='IMAGENET1K_V1')

        if freeze_backbone:
            self.freeze_backbone()

        # Replace the final classifier layer (576 -> 1024 -> 1)
        # MobileNetV3-Small classifier: Sequential(Linear(576,1024), Hardswish, Dropout, Linear(1024, 1000))
        in_features = self.backbone.classifier[3].in_features  # 1024
        self.backbone.classifier[3] = nn.Linear(in_features, 1)

    def freeze_backbone(self):
        """Freeze all layers except the classifier head."""
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        print("[Model] Backbone frozen. Only classifier head is trainable.")

    def unfreeze_last_n_blocks(self, n=2):
        """Unfreeze the last n InvertedResidual blocks + classifier for fine-tuning."""
        # First, freeze everything
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze classifier
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

        # Unfreeze last n feature blocks
        feature_blocks = list(self.backbone.features.children())
        for block in feature_blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"[Model] Unfroze last {n} blocks. Trainable: {trainable:,} / {total:,} params")

    def forward(self, x):
        return self.backbone(x).squeeze(1)  # [batch] logits

    def save(self, path):
        torch.save({
            'model_state_dict': self.state_dict(),
            'backbone_state_dict': self.backbone.features.state_dict(),
        }, path)
        print(f"[Model] Saved to {path}")

    @classmethod
    def load(cls, path, freeze_backbone=False):
        model = cls(freeze_backbone=freeze_backbone)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[Model] Loaded from {path}")
        return model
