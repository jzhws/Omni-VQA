from .siglip_encoder import SigLipVisionTower


def build_vision_tower(vision_tower_cfg, **kwargs):
    return SigLipVisionTower(vision_tower_cfg.mm_vision_tower, vision_tower_cfg, **kwargs)
