"""Small building blocks shared by the LRA neck and head."""

from torch import nn


class ConvAct(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 activation=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels,
                              out_channels,
                              kernel_size,
                              padding=kernel_size // 2)
        self.activate = nn.ReLU(inplace=True) if activation else nn.Identity()

    def forward(self, x):
        return self.activate(self.conv(x))
