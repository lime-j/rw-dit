import torch.nn as nn

try:
    from mmcv.utils import Registry, build_from_cfg
except ImportError:
    class Registry:
        def __init__(self, name):
            self.name = name
            self._module_dict = {}

        def register_module(self, name=None):
            def _register(cls):
                self._module_dict[name or cls.__name__] = cls
                return cls

            return _register

    def build_from_cfg(cfg, registry, default_args=None):
        args = dict(cfg)
        if default_args:
            for k, v in default_args.items():
                args.setdefault(k, v)
        obj_type = args.pop('type')
        cls = registry._module_dict[obj_type] if isinstance(obj_type, str) else obj_type
        return cls(**args)


MODELS = Registry('model')
MODULES = Registry('module')


def build(cfg, registry, default_args=None):
    if isinstance(cfg, list):
        return nn.ModuleList([build_from_cfg(cfg_, registry, default_args) for cfg_ in cfg])
    return build_from_cfg(cfg, registry, default_args)


def build_model(cfg, train_cfg=None, test_cfg=None):
    return build(cfg, MODELS, dict(train_cfg=train_cfg, test_cfg=test_cfg))


def build_module(cfg, default_args=None):
    return build(cfg, MODULES, default_args)
