import torch.nn as nn

from models.simclr import SimCLR


class SimCLRClassifier(nn.Module):
    def __init__(
        self,
        num_classes=10,
        feature_layer="encoder",
        **config,
    ):
        super().__init__()

        self.backbone = SimCLR(**config)
        self.encoder = self.backbone.encoder
        self.projection_head = self.backbone.projector

        self.feature_layer = feature_layer

        if feature_layer == "encoder":
            feature_dim = self.encoder.feature_dim

        elif feature_layer == "projection_1":
            feature_dim = self.projection_head.hidden_dim

        elif feature_layer == "projection_2":
            feature_dim = self.projection_head.hidden_dim

        elif feature_layer == "projection_3":
            feature_dim = self.projection_head.projection_dim

        else:
            raise ValueError(
                f"Unsupported feature layer: {feature_layer}"
            )
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        h = self.encoder(x)

        if self.feature_layer == "encoder":
            features = h
        else:
            features = self.projection_head(
                h,
                return_intermediate=True,
            )[self._projection_index()]

        return self.fc(features)

    def _projection_index(self):
        return {
            "projection_1": 0,
            "projection_2": 1,
            "projection_3": 2,
        }[self.feature_layer]
