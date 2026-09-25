"""Quantization-consistent minority repair (Sec. 5.2): train the low-rank factors and the
activation affine of the deployed TFMQ model with the clean-prediction objective of Eq. (13).
The refined grids of `--sites` are installed first and stay fixed; weights and quantizers of
the deployed model are frozen.

    python train_adapter.py --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
        --sites ckpt/tfmq_w6a6/sites.json --image_dir data/celeba/img_align_celeba \
        --partition_csv data/celeba/list_eval_partition.csv --out_dir ckpt/adapter_w6a6
"""
import argparse
import json
import time
from pathlib import Path

import torch as th

from common import add_common_args, build_fp, build_quant, get_device, load_images, log, seed_all, setup_logging
from repair import Repair, adapter_state, attach_adapter, noise_gap, refine_grids, tweedie


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser, sites="", image_dir="data/celeba/img_align_celeba", partition_csv="", crop=0,
                    n_images=10000, iters=5000, batch_size=8, accum=2, lr=5e-4, lr_min=5e-5, w_max=10.0,
                    rank=16, alpha=16, loss="clean", out_dir="ckpt/adapter_w6a6", log_every=50, eval_every=500)
    args = parser.parse_args()
    setup_logging(args.out_dir)
    log(vars(args))
    device = get_device(args)
    seed_all(args.seed)
    fp, diffusion = build_fp(args, device)
    qmodel = build_quant(args, fp)
    images = load_images(args.image_dir, args.n_images, args.image_size, args.seed, args.partition_csv, args.crop)
    T = diffusion.num_timesteps
    log(f"{len(images)} calibration images, {T} timesteps")

    sites = json.load(open(args.sites))["sites"] if args.sites else []
    repair = Repair()
    n_grid = refine_grids(qmodel, sites, repair)
    params = attach_adapter(qmodel, repair, args.rank, args.alpha)
    n_w = sum(1 for n, _ in qmodel.named_parameters() if n.endswith("lora_A"))
    n_a = sum(1 for n, _ in qmodel.named_parameters() if n.endswith("act_scale"))
    log(f"refined grids: {n_grid} quantizers at {len(sites)} sites; adapter: low-rank factors on {n_w} modules, "
        f"affine on {n_a} activation quantizers, {sum(p.numel() for p in params) / 1e6:.2f}M parameters")

    # verification inputs (F.3): 16 fixed images, fixed noise, the scoring level s = 0.8T
    x_v, t_v = images[:16], int(round(0.8 * T))
    noise_v = th.randn(x_v.shape, generator=th.Generator().manual_seed(args.seed))
    gap_stock = noise_gap(fp, qmodel, diffusion, x_v, noise_v, t_v)
    gap = noise_gap(fp, qmodel, diffusion, x_v, noise_v, t_v, repair)
    log(f"noise-prediction gap to FP at t={t_v}: stock {gap_stock:.5f}, refined grids + adapter(init) {gap:.5f}")

    opt = th.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = th.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr_min)
    alphas = th.tensor(diffusion.alphas_cumprod)
    t0 = time.time()
    for it in range(1, args.iters + 1):
        total = 0.0
        for _ in range(args.accum):
            idx = th.randint(0, len(images), (args.batch_size,))
            x0 = images[idx].to(device)
            flip = th.rand(args.batch_size, device=device) < 0.5
            x0 = th.where(flip[:, None, None, None], x0.flip(-1), x0)
            t_i = int(th.randint(0, T, (1,)))  # one timestep per micro-batch: per-timestep activation grids
            t = th.full((args.batch_size,), t_i, device=device, dtype=th.long)
            x_t = diffusion.q_sample(x0, t)
            with th.no_grad():
                eps_fp, x0_fp = tweedie(diffusion, fp, x_t, t)
            with repair.enabled():
                eps_q, x0_q = tweedie(diffusion, qmodel, x_t, t)
            if args.loss == "clean":  # Eq. (13) in clean-prediction space, cf. Eq. (17)
                a = float(alphas[t_i])
                loss = min(1.0, args.w_max * a / (1 - a)) * (x0_q - x0_fp).pow(2).mean()
            else:  # "plain": uniform noise-prediction distillation, w_t = 1 (Table 3)
                loss = (eps_q - eps_fp).pow(2).mean()
            (loss / args.accum).backward()
            total += loss.item() / args.accum
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if it % args.log_every == 0:
            log(f"it {it:5d}  loss {total:.5f}  lr {sched.get_last_lr()[0]:.2e}  {(time.time() - t0) / it:.2f}s/it")
        if it % args.eval_every == 0 or it == args.iters:
            gap = noise_gap(fp, qmodel, diffusion, x_v, noise_v, t_v, repair)
            log(f"[eval] it {it:5d}  noise-prediction gap at t={t_v}: {gap:.5f} (stock {gap_stock:.5f})")
    ckpt = {"adapter": adapter_state(qmodel), "sites": sites, "rank": args.rank, "alpha": args.alpha,
            "weight_bit": args.weight_bit, "act_bit": args.act_bit, "iters": args.iters, "loss": args.loss,
            "verify": {"x0": x_v, "noise": noise_v, "t": t_v, "gap": gap, "gap_stock": gap_stock}}
    path = Path(args.out_dir) / "adapter.pth"
    th.save(ckpt, path)
    log(f"saved {path} ({sum(v.numel() for v in ckpt['adapter'].values()) / 1e6:.2f}M adapter parameters)")


if __name__ == "__main__":
    main()
