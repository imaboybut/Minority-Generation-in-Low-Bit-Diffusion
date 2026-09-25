#!/usr/bin/env bash
# End-to-end CelebA pipeline for one bit configuration.
#   bash scripts/run_celeba.sh <W> <A> <mg_ours> [GPU]      e.g.  bash scripts/run_celeba.sh 6 6 1.6 0
# Paper settings (Table 10): mg = 0.4 for FP and TFMQ; mg = 1.6 (W6A6) / 0.5 (W4A8) for TFMQ + Ours.
set -euo pipefail
cd "$(dirname "$0")/.."
W=${1:?weight bits}; A=${2:?activation bits}; MG_OURS=${3:?mg scale for ours}; GPU=${4:-0}
CELEBA=data/celeba/img_align_celeba
PART=data/celeba/list_eval_partition.csv
Q=ckpt/tfmq_w${W}a${A}
AD=ckpt/adapter_w${W}a${A}
N=10000

# 1) deployed baseline: TFMQ post-training quantization
[ -f "$Q/ckpt.pth" ] || python calibrate.py --weight_bit "$W" --act_bit "$A" --out_dir "$Q" --gpu "$GPU"

# 2) Sec. 5.1: saliency ranking + K at the knee -> refined activation grids
[ -f "$Q/sites.json" ] || python select_sites.py --cali_ckpt "$Q/ckpt.pth" --weight_bit "$W" --act_bit "$A" \
    --image_dir "$CELEBA" --partition_csv "$PART" --out "$Q/sites.json" --gpu "$GPU"

# 3) Sec. 5.2: quantization-consistent adapter (Eq. 12-13)
[ -f "$AD/adapter.pth" ] || python train_adapter.py --cali_ckpt "$Q/ckpt.pth" --weight_bit "$W" --act_bit "$A" \
    --sites "$Q/sites.json" --image_dir "$CELEBA" --partition_csv "$PART" --out_dir "$AD" --gpu "$GPU"

# 4) SGMS sampling: FP / TFMQ / TFMQ + Ours (same seed = same noise)
[ -f samples/fp/samples_${N}x64x64x3.npz ] || \
    python sample.py --out_dir samples/fp --mg_scale 0.4 --num_samples "$N" --gpu "$GPU"
python sample.py --out_dir samples/w${W}a${A} --cali_ckpt "$Q/ckpt.pth" --weight_bit "$W" --act_bit "$A" \
    --mg_scale 0.4 --num_samples "$N" --gpu "$GPU"
python sample.py --out_dir samples/w${W}a${A}_ours --cali_ckpt "$Q/ckpt.pth" --weight_bit "$W" --act_bit "$A" \
    --adapter "$AD/adapter.pth" --mg_scale "$MG_OURS" --num_samples "$N" --gpu "$GPU"

