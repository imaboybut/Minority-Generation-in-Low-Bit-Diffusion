"""TFMQ-DM post-training quantization of the ADM CelebA model (the deployed baseline, App. F.1).

1. calibration set: 256 standard-sampling trajectories, x_t stored at 20 evenly spaced steps
2. weights: AdaRound / BRECQ block reconstruction (20k iterations) + TFMQ temporal-information
   block reconstruction; per-output-channel grids, last layer kept in full precision
3. activations: one per-tensor grid per sampling timestep, initialised by an MSE search and
   running min/max statistics on 256 trajectories stored at every step

    python calibrate.py --weight_bit 6 --act_bit 6 --out_dir ckpt/tfmq_w6a6
"""
import argparse
import logging
from pathlib import Path

import numpy as np
import torch as th

from common import add_common_args, build_fp, get_device, log, seed_all, setup_logging
from qdiff import build_quant_model
from qdiff.quant_model import TemporalInformationBlock
from qdiff.recon import reconstruct_model


def collect_trajectories(model, diffusion, n, batch_size, save_steps, image_size, device):
    """x_t along `n` standard DDPM trajectories, stored at `save_steps` respaced steps; returns
    (xs, ts) with ts on the original 1000-step scale (what the model receives)."""
    steps = list(range(diffusion.num_timesteps))[::-1]
    positions = np.linspace(0, len(steps) - 1, save_steps, dtype=int).tolist()
    selected = {steps[p] for p in positions}
    xs, ts = [], []
    for start in range(0, n, batch_size):
        b = min(batch_size, n - start)
        img = th.randn(b, 3, image_size, image_size, device=device)
        for i in steps:
            t = th.full((b,), i, device=device, dtype=th.long)
            if i in selected:
                xs.append(img.cpu())
                ts.append(th.full((b,), int(diffusion.timestep_map[i]), dtype=th.long))
            with th.no_grad():
                img = diffusion.p_sample(model, img, t, clip_denoised=True)["sample"]
        log(f"  trajectories {start + b}/{n}")
    return th.cat(xs), th.cat(ts)


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser, out_dir="ckpt/tfmq_w6a6", cali_st=20, cali_n=256, gen_batch=32, cali_batch=32,
                    cali_iters=20000, act_n=256, act_batch=16)
    args = parser.parse_args()
    setup_logging(args.out_dir)
    log(vars(args))
    device = get_device(args)
    seed_all(args.seed)
    out_dir = Path(args.out_dir)
    fp, diffusion = build_fp(args, device)

    cali_path = out_dir / "cali_data.pt"
    if cali_path.exists():
        d = th.load(cali_path)
        cali_data = (d["xs"], d["ts"])
    else:
        log("collecting weight-calibration trajectories")
        cali_data = collect_trajectories(fp, diffusion, args.cali_n, args.gen_batch, args.cali_st, args.image_size, device)
        th.save({"xs": cali_data[0], "ts": cali_data[1]}, cali_path)
    log(f"calibration data: xs {tuple(cali_data[0].shape)}")

    qnn = build_quant_model(fp, args.weight_bit, args.act_bit, args.sm_abit, w_scale_method="mse")
    tib = TemporalInformationBlock(qnn)
    qnn.set_quant_state(True, False)
    with th.no_grad():
        qnn(cali_data[0][:8].to(device), cali_data[1][:8].to(device))  # initialise the weight grids
    log("weight reconstruction (AdaRound / BRECQ + TFMQ temporal block)")
    reconstruct_model(qnn, tib, cali_data, batch_size=args.cali_batch, iters=args.cali_iters,
                      weight=0.01, b_range=(20, 2), warmup=0.2)
    qnn.set_quant_state(True, False)
    qnn.eval()
    ckpt = {"weight": {k: v.detach().cpu() for k, v in qnn.state_dict().items() if "act_quantizer" not in k},
            "meta": {"quant_method": "tfmq", "weight_bit": args.weight_bit, "act_bit": args.act_bit, "act_timesteps": []}}

    log("collecting activation-calibration trajectories (every timestep)")
    xs, ts = collect_trajectories(fp, diffusion, args.act_n, args.gen_batch, diffusion.num_timesteps, args.image_size, device)
    for k, timestep in enumerate(sorted(th.unique(ts).tolist(), reverse=True)):
        idx = (ts == timestep).nonzero().flatten().numpy()
        qnn.reset_act_quantizers()
        qnn.set_quant_state(True, True)
        with th.no_grad():
            init = np.random.choice(idx, min(args.act_batch, len(idx)), replace=False)
            qnn(xs[init].to(device), ts[init].to(device))
            qnn.set_running_stat(True)
            np.random.shuffle(idx)
            for s in range(0, len(idx), args.act_batch):
                qnn(xs[idx[s:s + args.act_batch]].to(device), ts[idx[s:s + args.act_batch]].to(device))
            qnn.set_running_stat(False)
        ckpt[f"act_{k}"] = qnn.act_state_dict()
        ckpt["meta"]["act_timesteps"].append(int(timestep))
        if k % 25 == 0:
            log(f"  activation grids for timestep {timestep} ({len(ckpt[f'act_{k}'])} tensors)")
    th.save(ckpt, out_dir / "ckpt.pth")
    log(f"saved {out_dir / 'ckpt.pth'}")


if __name__ == "__main__":
    main()
