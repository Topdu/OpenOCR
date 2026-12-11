"""Single-feature projection for the LRA detector.

The backbone emits one stride-16 map. This neck applies a 1x1 lateral
projection and a 3x3 refinement, which is the only part of the original
feature pyramid that the single-scale configuration used.
"""

from torch import nn

from opendet.modeling.blocks import ConvAct


class LRAProjection(nn.Module):

    def __init__(self, in_channels, out_channels=256, **kwargs):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [ConvAct(in_channels, out_channels, 1, False)])
        self.fpn_convs = nn.ModuleList(
            [ConvAct(out_channels, out_channels, 3, False)])
        self.out_channels = out_channels
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.fpn_convs[0](self.lateral_convs[0](x))
