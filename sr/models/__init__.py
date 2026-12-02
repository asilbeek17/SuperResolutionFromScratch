from .discriminator import VGGDiscriminator
from .edsr import EDSR
from .rrdb import RRDBNet
from .srcnn import SRCNN

_REGISTRY = {
    "srcnn": SRCNN,
    "edsr": EDSR,
    "rrdbnet": RRDBNet,
    "vgg_d": VGGDiscriminator,
}


def build_model(cfg):
    cfg = dict(cfg)
    name = cfg.pop("name").lower()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {list(_REGISTRY)}")
    return _REGISTRY[name](**cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
