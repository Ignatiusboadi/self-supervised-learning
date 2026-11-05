import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(
        self,
        input_dim,
        projection_dim=128,
        hidden_dim=None,
        num_layers=2,
    ):
        super().__init__()

        hidden_dim = hidden_dim or input_dim

        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim

        self.layers = nn.ModuleList()

        dimensions = [input_dim] + [hidden_dim] * (num_layers - 1)

        for in_dim, out_dim in zip(dimensions[:-1], dimensions[1:]):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(in_dim, out_dim, bias=False),
                    nn.BatchNorm1d(out_dim),
                    nn.ReLU(inplace=True),
                )
            )

        self.output_layer = nn.Linear(
            dimensions[-1],
            projection_dim,
        )

    def forward(self, x, return_intermediate=False):
        intermediate = []

        for layer in self.layers:
            x = layer(x)
            intermediate.append(x)

        x = self.output_layer(x)
        intermediate.append(x)

        if return_intermediate:
            return intermediate

        return x
