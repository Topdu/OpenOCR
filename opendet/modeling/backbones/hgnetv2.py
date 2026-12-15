"""HGNetv2 truncated at stride 16, matching the single-feature contract of OpenOCRv2-Det."""

from torch import nn
from .dcnv2 import DCNv2

# Pin both the architecture and weight recipe instead of following timm defaults.
HGNET_MODELS = {
    "hgnetv2_b2": ("hgnetv2_b2.ssld_stage2_ft_in1k", 768),
    "hgnetv2_b3": ("hgnetv2_b3.ssld_stage2_ft_in1k", 1024),
    "hgnetv2_b4": ("hgnetv2_b4.ssld_stage2_ft_in1k", 1024),
}


def create_hgnet_features(name, *, pretrained=False, checkpoint=None):
    """Only the export tool requests pretraining; construction/inference is offline.

    A local checkpoint is a full timm classification state dict. timm loads it
    strictly before removing stage 4 and the classifier (not after truncation).
    """
    if name not in HGNET_MODELS:
        raise ValueError(f"Unsupported HGNetv2 backbone: {name}")
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            'HGNetv2 requires timm==1.0.30. Install the dependencies in '
            'configs/det/openocrv2/requirements.txt.') from exc
    if checkpoint is not None and not pretrained:
        raise ValueError("A source checkpoint requires pretrained=True")
    tag, channels = HGNET_MODELS[name]
    features = timm.create_model(
        tag,
        pretrained=pretrained,
        features_only=True,
        out_indices=(2, ),
        pretrained_cfg_overlay={"file": str(checkpoint)}
        if checkpoint is not None else None,
    )
    if features.feature_info.reduction() != [
            16
    ] or features.feature_info.channels() != [channels]:
        raise RuntimeError(
            "HGNetv2 feature layout changed; expected one stride-16 NCHW feature"
        )
    # The unused final stage must be removed, otherwise DDP has unused parameters.
    if set(features._modules) != {"stem", "stages_0", "stages_1", "stages_2"}:
        raise RuntimeError(
            "HGNetv2 truncation changed; use the pinned timm version")
    return features


class DCNResidualAdapter(nn.Module):
    """Identity-initialized bottleneck using the original 3x3, 2-offset-group DCNv2."""

    def __init__(self, channels, bottleneck_channels):
        super().__init__()
        self.reduce = nn.Conv2d(channels, bottleneck_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(bottleneck_channels)
        self.dcn = DCNv2(bottleneck_channels, deform_groups=2)
        self.bn2 = nn.BatchNorm2d(bottleneck_channels)
        self.expand = nn.Conv2d(bottleneck_channels, channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        for module in (self.reduce, self.dcn, self.expand):
            nn.init.kaiming_normal_(module.weight,
                                    mode="fan_out",
                                    nonlinearity="relu")
        # Keep DCNv2's zero offset/mask-logit initialization (sigmoid mask=0.5).
        # Zero only the final BN scale: the entire added branch starts at zero,
        # even though all its parameters participate in the computation graph.
        nn.init.zeros_(self.bn3.weight)

    def forward(self, x):
        residual = self.relu(self.bn1(self.reduce(x)))
        residual = self.relu(self.bn2(self.dcn(residual)))
        return x + self.bn3(self.expand(residual))


class HGNetV2(nn.Module):

    def __init__(self, variant, norm_eval=False, deformable=False, **kwargs):
        super().__init__()
        if deformable and variant != "hgnetv2_b4":
            raise ValueError(
                "HGNetv2 DCNv2 adapters are currently supported for hgnetv2_b4 only"
            )
        self.name = variant
        self.norm_eval = norm_eval
        self.deformable = deformable
        self.features = create_hgnet_features(variant)
        self.out_channels = HGNET_MODELS[variant][1]
        self.dcn_adapters = nn.ModuleDict()
        if deformable:
            # Stage 2 (stride 8) influences the following HG stage; stage 3
            # (stride 16) supplies the detector projection. Preserve all timm keys.
            self.dcn_adapters["stages_1"] = DCNResidualAdapter(512, 128)
            self.dcn_adapters["stages_2"] = DCNResidualAdapter(1024, 256)

    def forward(self, images):
        if self.deformable:
            for name, stage in self.features.items():
                images = stage(images)
                if name in self.dcn_adapters:
                    images = self.dcn_adapters[name](images)
            return images
        return self.features(images)[0]

    def train(self, mode=True):
        super().train(mode)
        if mode and self.norm_eval:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self
