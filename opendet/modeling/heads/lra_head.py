"""Dense and sparse low-rank approximation head for arbitrary contours.

Each text instance is predicted as a small set of coefficients over a fixed
basis. The dense branch classifies every location of the coefficient map and
regresses the coefficients of the instance centered there. The sparse branch
does the same on a compact set of candidates, which keeps tiny and heavily
overlapping instances separable.
"""

import math

from torch import nn
from torch.nn import functional as F

from opendet.modeling.blocks import ConvAct


class LRAHead(nn.Module):

    def __init__(self,
                 in_channels=256,
                 num_coefficients=14,
                 upsample=4,
                 **kwargs):
        super().__init__()
        self.upsample = upsample
        self.stride = 16 // upsample
        self.num_coefficients = num_coefficients
        self.cls_convs = nn.Sequential(ConvAct(in_channels, 32),
                                       ConvAct(32, 32))
        self.out_conv_cls_dense = nn.Conv2d(32, 1, 3, padding=1)
        self.out_conv_reg_dense = nn.Conv2d(32, num_coefficients, 3, padding=1)
        self.out_conv_cls_sparse = nn.Conv2d(32, 1, 3, padding=1)
        self.out_conv_reg_sparse = nn.Conv2d(32,
                                             num_coefficients,
                                             3,
                                             padding=1)
        for layer in (self.out_conv_cls_dense, self.out_conv_reg_dense,
                      self.out_conv_reg_sparse):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.out_conv_cls_sparse.bias, -math.log(99))

    def forward(self, feature, data=None, **kwargs):
        feature = F.interpolate(feature,
                                scale_factor=self.upsample,
                                mode='bilinear',
                                align_corners=False)
        feature = self.cls_convs(feature)
        return {
            'dense_logits': self.out_conv_cls_dense(feature),
            'dense_coefficients': self.out_conv_reg_dense(feature),
            'sparse_logits': self.out_conv_cls_sparse(feature),
            'sparse_coefficients': self.out_conv_reg_sparse(feature),
        }
