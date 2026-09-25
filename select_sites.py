"""Bit allocation guided by clean predictions (Sec. 5.1): rank every activation quantizer of the
deployed model by the saliency of Eq. (11), set K at the knee of the cumulative error curve
(App. F.2) and write the K selected sites.

    python select_sites.py --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
        --image_dir data/celeba/img_align_celeba --partition_csv data/celeba/list_eval_partition.csv \
        --out ckpt/tfmq_w6a6/sites.json
"""
import argparse
import json

from common import add_common_args, build_fp, build_quant, get_device, load_images, log, seed_all, setup_logging
from repair import NoiseGapSet, error_curve, exhaustive_scan, high_noise_timesteps, knee, saliency


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser, image_dir="data/celeba/img_align_celeba", partition_csv="", crop=0, n_images=64,
                    batch_size=8, n_t=8, n_max=10, knee_ratio=0.1, K=0, exhaustive=False, out="sites.json")
    args = parser.parse_args()
    setup_logging()
    device = get_device(args)
    seed_all(args.seed)
    fp, diffusion = build_fp(args, device)
    qmodel = build_quant(args, fp)
    images = load_images(args.image_dir, args.n_images, args.image_size, args.seed, args.partition_csv, args.crop)
    t_hn = high_noise_timesteps(diffusion)
    log(f"{len(images)} calibration images; T_hn = {len(t_hn)} steps (t >= {t_hn[0]} of {diffusion.num_timesteps})")

    ranked = saliency(fp, qmodel, diffusion, images, t_hn, args.batch_size, args.n_t, args.seed)
    log(f"saliency over {len(ranked)} sites, top-10:")
    for name, s in ranked[:10]:
        log(f"  {s:+.4e}  {name}")

    gap_set = NoiseGapSet(fp, diffusion, images, t_hn, args.batch_size, args.n_t, args.seed + 1)
    ranking = [n for n, _ in ranked]
    curve = error_curve(qmodel, gap_set, ranking, args.n_max)
    K = args.K or knee(curve, args.knee_ratio)
    log("cumulative noise-prediction RMS over T_hn, sites restored in saliency order:")
    for n, v in enumerate(curve):
        log(f"  N={n:2d}  {v:.5f}" + (f"  <- K" if n == K else ""))
    sites = ranking[:K]
    log(f"selected K={K}: {sites}")

    result = {"weight_bit": args.weight_bit, "act_bit": args.act_bit, "K": K, "sites": sites,
              "ranking": ranked, "curve": curve, "high_noise_timesteps": t_hn}
    if args.exhaustive:
        gains = exhaustive_scan(qmodel, gap_set)
        log("exhaustive single-site scan, top-10 (gain, saliency rank):")
        for name, g in gains[:10]:
            log(f"  {g:+.5f}  #{ranking.index(name) + 1:<3d} {name}")
        result["exhaustive"] = gains
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
