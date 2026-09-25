"""Model / diffusion construction. The defaults are the ADM CelebA 64x64 configuration of SGMS
(unconditional, cosine schedule, learned variance, 250 respaced DDPM steps)."""
import argparse

from . import gaussian_diffusion as gd
from .respace import SpacedDiffusion, space_timesteps
from .unet import UNetModel


def model_and_diffusion_defaults():
    return dict(
        image_size=64, num_channels=192, num_res_blocks=3, num_heads=4, num_heads_upsample=-1,
        num_head_channels=64, attention_resolutions="32,16,8", channel_mult="", dropout=0.1,
        class_cond=False, use_checkpoint=False, use_scale_shift_norm=True, resblock_updown=True,
        use_new_attention_order=True, learn_sigma=True, diffusion_steps=1000, noise_schedule="cosine",
        timestep_respacing="250",
    )


def create_model_and_diffusion(image_size, class_cond, learn_sigma, num_channels, num_res_blocks, channel_mult,
                               num_heads, num_head_channels, num_heads_upsample, attention_resolutions, dropout,
                               diffusion_steps, noise_schedule, timestep_respacing, use_checkpoint,
                               use_scale_shift_norm, resblock_updown, use_new_attention_order):
    if channel_mult == "":
        channel_mult = {512: (0.5, 1, 1, 2, 2, 4, 4), 256: (1, 1, 2, 2, 4, 4), 128: (1, 1, 2, 3, 4),
                        64: (1, 2, 3, 4)}[image_size]
    else:
        channel_mult = tuple(int(c) for c in channel_mult.split(","))
    attention_ds = [image_size // int(res) for res in attention_resolutions.split(",")]
    model = UNetModel(
        image_size=image_size, in_channels=3, model_channels=num_channels,
        out_channels=(6 if learn_sigma else 3), num_res_blocks=num_res_blocks,
        attention_resolutions=tuple(attention_ds), dropout=dropout, channel_mult=channel_mult,
        num_classes=(1000 if class_cond else None), use_checkpoint=use_checkpoint, num_heads=num_heads,
        num_head_channels=num_head_channels, num_heads_upsample=num_heads_upsample,
        use_scale_shift_norm=use_scale_shift_norm, resblock_updown=resblock_updown,
        use_new_attention_order=use_new_attention_order,
    )
    betas = gd.get_named_beta_schedule(noise_schedule, diffusion_steps)
    diffusion = SpacedDiffusion(
        use_timesteps=space_timesteps(diffusion_steps, timestep_respacing or str(diffusion_steps)),
        betas=betas,
        model_var_type=gd.ModelVarType.LEARNED_RANGE if learn_sigma else gd.ModelVarType.FIXED_LARGE,
    )
    return model, diffusion


def add_dict_to_argparser(parser, default_dict):
    for k, v in default_dict.items():
        v_type = type(v)
        if v is None:
            v_type = str
        elif isinstance(v, bool):
            v_type = str2bool
        parser.add_argument(f"--{k}", default=v, type=v_type)


def args_to_dict(args, keys):
    return {k: getattr(args, k) for k in keys}


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if v.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("boolean value expected")
