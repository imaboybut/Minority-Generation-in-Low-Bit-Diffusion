# Restoring Minority Generation in Low-Bit Diffusion Models with a Plug-in Repair

**ICLR 2027** · [Paper (PDF)](https://openreview.net/pdf?id=n4iNw5dLd7) · [OpenReview](https://openreview.net/forum?id=n4iNw5dLd7)

Jinwoo Chung, Soobin Um†, Jangho Kim† († co-corresponding authors)

Official PyTorch implementation of a lightweight **plug-in repair for minority generation in low-bit diffusion models**.
Low-bit quantization can degrade minority generation even when standard generation quality is preserved.
We identify the amplification of quantization error in high-noise clean estimates and address it through
**selective bit allocation** and a **quantization-consistent low-rank adapter**. The repair restores minority
generation while retaining the efficiency of low-bit inference.

<p align="center"><img src="assets/figure1.png" width="100%" alt="Figure 1. Standard and minority sampling with full precision, W6A6 quantization, and our plug-in repair on CelebA and ImageNet."></p>

**Figure 1.** Under W6A6 quantization, standard samples retain their quality, while minority samples
can lose rare attributes and fidelity. Our repair recovers these attributes. The top row shows ADM on
CelebA and the bottom row shows DiT-XL/2 on ImageNet (space shuttle).

**Keywords** · minority generation · low-bit diffusion models · post-training quantization · PTQ ·
diffusion quantization · minority sampling · low-rank adaptation · selective bit allocation · SGMS ·
TFMQ-DM · ADM · DiT · W6A6 · W4A8 · efficient inference · ICLR 2027

## Contents

The released code covers ADM CelebA 64×64 with TFMQ-DM and SGMS, including the deployed low-bit
baseline, the plug-in repair (Sec. 5), and the minority-generation protocol (Appendix F).

| Path | What it is |
|---|---|
| `common.py` | Model construction, checkpoint loading, image loading |
| `repair.py` | Saliency, knee selection, refined grids, quantization-consistent adapter, and gate (Sec. 5) |
| `calibrate.py` | TFMQ post-training quantization of ADM (Appendix G.1) |
| `select_sites.py` | Bit allocation guided by clean predictions (Sec. 5.1, Eqs. 10–11) |
| `train_adapter.py` | Low-rank correction on the deployed grid and activation affine (Sec. 5.2, Eqs. 12–13) |
| `sample.py` | SGMS sampling with FP / TFMQ / TFMQ + Ours (repair in the score branch) |
| `guided_diffusion/` | ADM UNet and diffusion (openai/guided-diffusion) with the SGMS sampler |
| `qdiff/` | Fake quantization (Q-Diffusion / TFMQ-DM), quantizers, AdaRound, block reconstruction |
| `scripts/run_celeba.sh` | End-to-end pipeline for one bit configuration |

## Setup

```bash
git clone https://github.com/imaboybut/Minority-Generation-in-Low-Bit-Diffusion.git
cd Minority-Generation-in-Low-Bit-Diffusion
conda create -n repair python=3.11 && conda activate repair
pip install torch torchvision && pip install -r requirements.txt
```

* `checkpoints/celeba_adm.pt`: the ADM CelebA 64x64 model released with SGMS
  (unconditional, cosine schedule, learned variance; the model flags are the defaults of every script).
* `data/celeba/img_align_celeba/*.jpg` and `data/celeba/list_eval_partition.csv` (CelebA).
* Every script takes `--gpu <id>`; a single NVIDIA RTX A6000 was used for all experiments.

## Pipeline

`bash scripts/run_celeba.sh 6 6 1.6` runs everything below for W6A6 (`bash scripts/run_celeba.sh 4 8 0.5` for W4A8).

**1. Deployed baseline: TFMQ-DM** (256 standard trajectories x 20 steps, AdaRound / BRECQ 20k
iterations, temporal-information block, one activation grid per timestep, last layer in FP)
```bash
python calibrate.py --weight_bit 6 --act_bit 6 --out_dir ckpt/tfmq_w6a6
```

**2. Selective bit allocation (Sec. 5.1).** One backward pass per batch scores all 190 activation
quantizers with Eq. (11) on timesteps drawn from T_hn = {t : alpha_t <= 0.1}; the sites are restored
in ranked order and K is set at the knee of the cumulative error curve (Appendix G.2).
```bash
python select_sites.py --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
    --image_dir data/celeba/img_align_celeba --partition_csv data/celeba/list_eval_partition.csv \
    --out ckpt/tfmq_w6a6/sites.json          # --exhaustive adds the single-site scan of App. B
```
Expected for ADM CelebA (Table 5): K = 4, `input_blocks.0.0`, `output_blocks.15/14/13.0.skip_connection`.

**3. Quantization-consistent minority repair (Sec. 5.2).** Rank-16 factors on all 174 weight-quantized
modules, `W_repair = Q(Q(W) + BA)` on the deployed grid (STE), per-channel activation affine with a
per-timestep scalar on all 190 activation quantizers, refined grids at the K sites. Objective Eq. (13)
(clean-prediction distillation, w_max = 10) on 10,000 random training images with flips, all timesteps,
5,000 iterations, batch 8 x 2, AdamW 5e-4 -> 5e-5 (cosine). The final iterate is kept, together with the
noise-prediction gap to FP on 16 fixed images at s = 0.8T that the sampler re-checks after fusing.
```bash
python train_adapter.py --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
    --sites ckpt/tfmq_w6a6/sites.json --image_dir data/celeba/img_align_celeba \
    --partition_csv data/celeba/list_eval_partition.csv --out_dir ckpt/adapter_w6a6
```

**4. SGMS minority sampling** (DDPM 250 steps, LPIPS score at s = 0.8T every 5 steps, L-inf normalised
guidance; the reverse update always uses the stock quantized model, the repair is enabled only inside
the score branch). All rows share `--seed`, i.e. the initial and ancestral noise.
```bash
python sample.py --out_dir samples/fp        --mg_scale 0.4
python sample.py --out_dir samples/w6a6      --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 --mg_scale 0.4
python sample.py --out_dir samples/w6a6_ours --cali_ckpt ckpt/tfmq_w6a6/ckpt.pth --weight_bit 6 --act_bit 6 \
    --adapter ckpt/adapter_w6a6/adapter.pth --mg_scale 1.6
```
`--mg_scale 0` is standard sampling. The guidance scale is selected per row by a sweep (Table 11):
0.4 / 0.4 / 1.6 for FP / TFMQ / TFMQ + Ours at W6A6 and 0.4 / 0.4 / 0.5 at W4A8.

## Results (Table 1, ADM CelebA 64x64, SGMS)

| Bits | Method | cFID | sFID | Prec. | Rec. | Size (MB) |
|---|---|---|---|---|---|---|
| FP | Full precision + SGMS | 19.80 | 8.90 | 0.851 | 0.551 | 1179.7 |
| W6A6 | TFMQ + SGMS | 27.89 | 9.38 | 0.775 | 0.511 | 221.2 |
| W6A6 | **TFMQ + SGMS + Ours** | 19.46 | 7.93 | 0.781 | 0.548 | 240.7 |
| W4A8 | TFMQ + SGMS | 16.07 | 8.21 | 0.774 | 0.574 | 147.4 |
| W4A8 | **TFMQ + SGMS + Ours** | 15.56 | 7.48 | 0.788 | 0.584 | 166.9 |

Size for Ours includes the stored factors (18.9 MB in FP16) and the activation affine (0.55 MB);
9.72M trainable parameters (Table 12).

## Citation

If you find this work useful in your research, please cite our paper.

```bibtex
@inproceedings{chung2027restoring,
  title     = {Restoring Minority Generation in Low-Bit Diffusion Models with a Plug-in Repair},
  author    = {Chung, Jinwoo and Um, Soobin and Kim, Jangho},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=n4iNw5dLd7}
}
```
