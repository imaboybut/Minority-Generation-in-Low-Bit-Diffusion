"""Shared helpers: argument defaults, model construction, calibration checkpoints, image loading."""
import argparse
import copy
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch as th
from PIL import Image

from guided_diffusion.script_util import (add_dict_to_argparser, args_to_dict, create_model_and_diffusion,
                                          model_and_diffusion_defaults)
from qdiff import build_quant_model, load_tfmq_checkpoint

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def setup_logging(out_dir=None, name="log.txt"):
    handlers = [logging.StreamHandler(sys.stdout)]
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(Path(out_dir) / name))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", handlers=handlers)


def log(msg):
    logging.info(msg)


def add_common_args(parser, **overrides):
    """ADM CelebA model flags, checkpoint paths and the bit configuration."""
    d = dict(model_path="checkpoints/celeba_adm.pt", cali_ckpt="", weight_bit=6, act_bit=6, sm_abit=8, seed=0, gpu=0)
    d.update(model_and_diffusion_defaults())
    d.update(overrides)
    add_dict_to_argparser(parser, d)
    return parser


def get_device(args):
    if th.cuda.is_available():
        th.cuda.set_device(args.gpu)
        return th.device(f"cuda:{args.gpu}")
    return th.device("cpu")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)


def freeze(model):
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_fp(args, device):
    """Full-precision ADM and its (respaced) diffusion."""
    model, diffusion = create_model_and_diffusion(**args_to_dict(args, model_and_diffusion_defaults().keys()))
    model.load_state_dict(th.load(args.model_path, map_location="cpu"))
    model.to(device).eval()
    return freeze(model), diffusion


def build_quant(args, fp_model):
    """Deployed TFMQ model (W{weight_bit}A{act_bit}) restored from `args.cali_ckpt`."""
    qnn = build_quant_model(copy.deepcopy(fp_model), args.weight_bit, args.act_bit, args.sm_abit, w_scale_method="max")
    load_tfmq_checkpoint(qnn, args.cali_ckpt, args.image_size)
    return freeze(qnn)


def center_crop_arr(pil_image, image_size, crop=0):
    """guided-diffusion preprocessing (optionally a fixed center crop first, e.g. 140 for CelebA)."""
    if crop:
        w, h = pil_image.size
        left, top = (w - crop) // 2, (h - crop) // 2
        pil_image = pil_image.crop((left, top, left + crop, top + crop))
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy, cx = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]


def list_images(image_dir, partition_csv=""):
    """Sorted image paths under `image_dir`; with a CelebA partition file, the training split only."""
    paths = sorted(p for p in Path(image_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if partition_csv:
        train = set()
        for line in Path(partition_csv).read_text().splitlines()[1:]:
            name, part = line.replace(",", " ").split()[:2]
            if int(part) == 0:
                train.add(name)
        paths = [p for p in paths if p.name in train]
    if not paths:
        raise FileNotFoundError(f"no images under {image_dir}")
    return paths


def load_images(image_dir, n, image_size, seed=0, partition_csv="", crop=0):
    """`n` images drawn uniformly at random (fixed seed) as a float tensor (n, 3, H, W) in [-1, 1]."""
    paths = list_images(image_dir, partition_csv)
    if n < len(paths):
        paths = random.Random(seed).sample(paths, n)
    arrs = [center_crop_arr(Image.open(p).convert("RGB"), image_size, crop) for p in paths]
    x = th.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    return x


def save_grid(arr, path, cols=8):
    """Save a uint8 (N, H, W, 3) array as an image grid."""
    n = len(arr)
    rows = (n + cols - 1) // cols
    pad = rows * cols - n
    if pad:
        arr = np.concatenate([arr, np.zeros((pad, *arr.shape[1:]), dtype=arr.dtype)])
    grid = np.concatenate([np.concatenate(arr[r * cols:(r + 1) * cols], axis=1) for r in range(rows)], axis=0)
    Image.fromarray(grid).save(path)
