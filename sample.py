"""Self-guided minority sampling (SGMS, Um & Ye 2024; DDPM 250 steps, LPIPS score at s = 0.8T
every 5 steps) with the full-precision model, the deployed TFMQ model, or the TFMQ model with
the plug-in repair enabled inside the minority-score branch. All rows share the seed, i.e. the
initial and ancestral noise. `--mg_scale 0` is standard sampling.

    python sample.py --out_dir samples/fp --mg_scale 0.4
    python sample.py --out_dir samples/w6a6 --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 --mg_scale 0.4
    python sample.py --out_dir samples/w6a6_ours --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
        --adapter ckpt/adapter_w6a6/adapter.pth --mg_scale 1.6
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch as th

from common import add_common_args, build_fp, build_quant, get_device, log, save_grid, seed_all, setup_logging
from repair import Repair, install_adapter, noise_gap, refine_grids


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser, out_dir="samples/run", num_samples=10000, batch_size=16, adapter="", sites="",
                    mg_scale=0.4, p_ratio=0.8, inter_rate=5, use_lpips=True, mg_clip_denoised=False,
                    clip_denoised=True, verify_tol=5e-4)
    args = parser.parse_args()
    setup_logging(args.out_dir)
    log(vars(args))
    device = get_device(args)
    fp, diffusion = build_fp(args, device)
    model = fp
    repair = Repair()
    if args.cali_ckpt:
        model = build_quant(args, fp)
        if args.adapter:
            ckpt = th.load(args.adapter, map_location="cpu", weights_only=False)
            assert (ckpt["weight_bit"], ckpt["act_bit"]) == (args.weight_bit, args.act_bit), "adapter / bit mismatch"
            install_adapter(model, repair, ckpt)
            v = ckpt["verify"]
            gap = noise_gap(fp, model, diffusion, v["x0"], v["noise"], v["t"], repair)
            log(f"repair: {len(ckpt['sites'])} refined sites + fused adapter; noise-prediction gap at t={v['t']}: "
                f"{gap:.5f} (trained {v['gap']:.5f}, stock {v['gap_stock']:.5f})")
            if abs(gap - v["gap"]) > args.verify_tol:
                raise RuntimeError("the fused adapter does not reproduce the trained model")
        elif args.sites:
            sites = json.load(open(args.sites))["sites"]
            log(f"refined grids only: {refine_grids(model, sites, repair)} quantizers at {len(sites)} sites")
        diffusion.score_branch = repair.enabled
        del fp
        th.cuda.empty_cache()

    mg_kwargs = None
    if args.mg_scale != 0:
        loss_lpips = None
        if args.use_lpips:
            import lpips
            loss_lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
            for p in loss_lpips.parameters():
                p.requires_grad_(False)
        mg_kwargs = dict(mg_scale=args.mg_scale, p_ratio=args.p_ratio, inter_rate=args.inter_rate,
                         mg_clip_denoised=args.mg_clip_denoised, use_normed_grad=True, loss_lpips=loss_lpips)
    log(f"sampling {args.num_samples} images, mg_kwargs={ {k: v for k, v in (mg_kwargs or {}).items() if k != 'loss_lpips'} }")

    seed_all(args.seed)  # after every model is built: identical noise for every compared row
    samples = []
    while sum(len(s) for s in samples) < args.num_samples:
        x = diffusion.p_sample_loop(model, (args.batch_size, 3, args.image_size, args.image_size),
                                    clip_denoised=args.clip_denoised, mg_kwargs=mg_kwargs)
        samples.append(((x + 1) * 127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).cpu().numpy())
        log(f"  {sum(len(s) for s in samples)} / {args.num_samples}")
    arr = np.concatenate(samples)[:args.num_samples]
    out = Path(args.out_dir) / f"samples_{'x'.join(map(str, arr.shape))}.npz"
    np.savez(out, arr)
    save_grid(arr[:64], Path(args.out_dir) / "grid.png")
    log(f"saved {out}")


if __name__ == "__main__":
    main()
