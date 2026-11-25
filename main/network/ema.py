"""FP32 shadow weights for the training policy. Inference uses a separate model."""
import torch


@torch.no_grad()
def reset(model):
    model.ema = {name: value.detach().clone().float() if value.is_floating_point()
                 else value.detach().clone() for name, value in model.state_dict().items()}


@torch.no_grad()
def update(model, decay=.99):
    shadow = getattr(model, "ema", None)
    if shadow is None:
        return
    current = model.state_dict()
    if current.keys() != shadow.keys():
        raise ValueError("EMA tensors changed during training")
    for name, value in current.items():
        if value.is_floating_point():
            shadow[name].lerp_(value.float(), 1 - decay)
        else:
            shadow[name].copy_(value)


def read(path, model):
    shadow = torch.load(path, map_location=model.device, weights_only=True)
    current = model.state_dict()
    if current.keys() != shadow.keys() or any(
        old.shape != current[k].shape or old.dtype != (torch.float32 if current[k].is_floating_point() else current[k].dtype)
        for k, old in shadow.items()
    ):
        raise ValueError("EMA checkpoint has incompatible tensors")
    return shadow
