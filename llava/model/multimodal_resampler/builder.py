from torch import nn


class IdentityMap(nn.Identity):
    @property
    def config(self):
        return {"mm_resampler_type": None}


def build_vision_resampler(model_args, **kwargs):
    if getattr(model_args, "mm_resampler_type", None) is not None:
        raise ValueError("Expected an Omni-VQA checkpoint without a vision resampler")
    return IdentityMap()
