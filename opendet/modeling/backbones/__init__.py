__all__ = ['build_backbone']


def build_backbone(config):
    if config.get('name') == 'HGNetV2':
        from .hgnetv2 import HGNetV2
        config.pop('name')
        return HGNetV2(**config)

    # det backbone
    from .repvit import RepSVTR_det

    support_dict = ['RepSVTR_det']

    module_name = config.pop('name')
    assert module_name in support_dict, Exception(
        'head only support {}'.format(support_dict))
    module_class = eval(module_name)(**config)
    return module_class
