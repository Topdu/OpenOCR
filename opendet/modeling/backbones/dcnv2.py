"""Modulated deformable convolution used by the HGNetv2 residual adapters."""

import torch
from torch import nn
from torchvision.ops import deform_conv2d


class DCNv2(nn.Conv2d):
    """Modulated deformable convolution with learned offsets and masks."""

    def __init__(self, channels, stride=1, deform_groups=2):
        super().__init__(channels,
                         channels,
                         3,
                         stride=stride,
                         padding=1,
                         bias=False)
        self.conv_offset = nn.Conv2d(channels,
                                     deform_groups * 27,
                                     3,
                                     stride=stride,
                                     padding=1)
        nn.init.zeros_(self.conv_offset.weight)
        nn.init.zeros_(self.conv_offset.bias)

    def forward(self, x):
        offset_y, offset_x, mask = self.conv_offset(x).chunk(3, dim=1)
        return deform_conv2d(
            x,
            torch.cat((offset_y, offset_x), dim=1),
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            mask=mask.sigmoid(),
        )
