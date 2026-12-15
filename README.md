# TDCNet

**Paper:** *TDCNet: Texture-Guided Diffusion Classification of Tuberculosis in Chest Radiographs With Lung-Guided Inputs*  
Yunping Zheng, Xingqi Wu, and Mudar Sarem  
*(manuscript targeting IEEE Transactions on Medical Imaging)*

**TDCNet** (*Texture-guided Diffusion Conditional Network*) is the minimum runnable code for the method above: a nested diffusion ensemble for tuberculosis (TB) chest X-ray classification with a lung-guided crop, a TransNeXt visual pathway, a NAM-light WLD-144 texture pathway, and a frozen one-sided (upward) fusion rule.

<p align="center">
  <img src="docs/figures/overview.svg" alt="TDCNet pipeline overview" width="920"/>
</p>

<p align="center"><em>Figure 1. TDCNet overview: lung-guided crop → five visual CDMs + one texture CDM → upward-conflict fusion.</em></p>

## Highlights

| Item | Setting |
|------|---------|
| Input | HER-Seg lung-box crop (\(\tau=0.5\)) |
| Visual members | TransNeXt hierarchical guides → CDMs `vis0`–`vis4` |
| Texture member | NAM-light WLD-144 → TextureClassifier → Texture CDM |
| Fusion (default) | **upward_conflict**, `visual_mass=0.5` (texture base; visual may only lift Normal→TB) |
| Protocol | train seed `4444`, MC=`20`, \(T_{\mathrm{cal}}=0.1737\), test batch `70` |

### Reported test metrics (TB Chest X-ray Database)

| Method | Acc. | Sens. | Spec. | BAcc |
|--------|-----:|------:|------:|-----:|
| **TDCNet** (paper) | **99.17%** | **98.57%** | **99.29%** | **98.93%** |

> Numbers follow the frozen texture-anchored protocol in the manuscript. Equal-vote six-route aggregation is retained only as a contrast tool in this repo.

## Method sketch

```mermaid
flowchart LR
  CXR[CXR] --> Crop[Lung-guided crop]
  Crop --> TN[TransNeXt + Mapping]
  Crop --> WLD[NAM-light WLD-144]
  TN --> V[CDM vis0–vis4]
  WLD --> TexClf[TextureClassifier]
  TexClf --> T[Texture CDM]
  V --> Fuse[Upward-conflict fusion]
  T --> Fuse
  Fuse --> Y[Prediction]
```

This repository contains **only the main training / testing / fusion pipeline**. Probe, control, evidence-chain, and five-fold CV orchestration are not included.

## What this repo trains

1. **Backbone** (`mapping/train_transformer.py`) — TransNeXt-Tiny (default), ViT-B/16, or Swin-T on 224×224 grayscale CXR.
2. **Mapping MLPs** (`mapping/train_mapping.py`) — one frozen MLP per visual CDM route.
3. **Visual CDMs** (`diffusion/`) — five CARD-style routes (`mlp_idx` 0–4).
4. **Texture CDM** (optional sixth route) — route 3 guided by a frozen `TextureClassifier` on NAM WLD-144.

## Layout

```
mapping/                 backbone, Mapping MLPs, TextureClassifier
mapping/inspect_layer/   probability conversion + six-route fusion
diffusion/               CDM train / test, configs, launchers
NAM-CXR-light/           NAMLab Linux sources (WLD-144 extractor)
docs/protocol.md         locked hyperparameters
docs/figures/            overview figure for this README
data/                    put ImageFolder splits here (not shipped)
```

## Data

Not included. Use ImageFolder:

```
data/TB_Chest_Radiography_Database/{training,validation,testing}/{Normal,Tuberculosis}/
```

HER-Seg dual-lung crops (Texture / crop arm):

```
data/TB_Chest_Radiography_Database_HERSEG_CROP/{training,validation,testing}/{Normal,Tuberculosis}/
```

Split a flat `Normal/` + `Tuberculosis/` folder with `python split.py --root_dir /path/to/dataset`.

## Environment

Python 3.8+ with CUDA PyTorch. Install:

```bash
pip install -r requirements.txt
```

Edit paths in `env.sh`, then:

```bash
chmod +x env.sh diffusion/training_scripts/*.sh
source env.sh
```

## Phase 1 — visual pathway (full image)

```bash
source env.sh
# TransNeXt full (backbone → mapping → 5 CDMs)
bash $TDCNET/diffusion/training_scripts/run_transnext_full.sh
# or ViT
bash $TDCNET/diffusion/training_scripts/run_vit_full.sh

# write trained_diffusion_ckpt_path into the yml, then test
STAGE=integrate bash $TDCNET/diffusion/training_scripts/run_transnext_full.sh
BACKBONE=transnext DEVICE=0 TEST_SEED=42 \
  bash $TDCNET/diffusion/training_scripts/test_phase1_backbone.sh
```

Crop arm (TransNeXt + HER-Seg crop, separate weight dirs):

```bash
bash $TDCNET/diffusion/training_scripts/run_transnext_crop.sh
```

GPU pools: `BACKBONE_DEVICE`, `MAPPING_GPUS`, `DIFFUSION_GPUS`. Each CDM occupies ~10 GB.

## Texture CDM (optional sixth route)

1. Build NAM-CXR-light (`NAM-CXR-light/README.md`) and export WLD-144 to  
   `mapping/features/nam_cxr_light_wld144/{training,validation,testing}.npz`  
   (keys: `lbp`, `labels`, `paths`).
2. Train the frozen texture MLP:

```bash
$PYTHON mapping/train_texture.py \
  --feature-dir $TDCNET/mapping/features/nam_cxr_light_wld144 \
  --output $TDCNET/mapping/models/texture/seed_4444/best.pth \
  --seed 4444
```

3. Train Texture CDM (`mlp_idx=3`) on crop images:

```bash
source env.sh
bash $TDCNET/diffusion/training_scripts/train_texture_cdm.sh
```

`NAM_FEATURE_DIR` and `TEXTURE_CKPT` override config paths.

## Six-route fusion (TDCNet default)

After saving per-route NPZ packs (`{valid,test}_{vis0..vis4,texture}_mc20.npz` with `keys/y/pred_mc/p_off`):

```bash
# Freeze the upward-conflict rule on validation (no gate training)
$PYTHON mapping/inspect_layer/six_route_residual_fusion.py check-upward \
  --dev-dir /path/to/valid_npz_dir \
  --out-dir /path/to/fusion_upward_v2_valid

# Evaluate the frozen rule on held-out test
$PYTHON mapping/inspect_layer/six_route_residual_fusion.py evaluate \
  --in-dir /path/to/test_npz_dir \
  --model /path/to/fusion_upward_v2_valid/fusion_model.json \
  --out-dir /path/to/frozen_test \
  --confirm-final-test
```

Equal-vote six-route aggregation (legacy contrast) is available via `mapping/inspect_layer/aggregate_six_official_ece.py`.

Probability conversion for CDM responses is `softmax(-(y0-1)^2 / 0.1737)` in float64 (`ira_calibration.py`).

## Citation

If you use this code, please cite the manuscript (bibtex will be updated upon acceptance):

```bibtex
@article{zheng2026tdcnet,
  title   = {TDCNet: Texture-Guided Diffusion Classification of Tuberculosis in Chest Radiographs With Lung-Guided Inputs},
  author  = {Zheng, Yunping and Wu, Xingqi and Sarem, Mudar},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  note    = {manuscript}
}
```

## Third-party code

| Path | Source | License |
|------|--------|---------|
| `mapping/models/TransNeXt-main/` | [TransNeXt](https://github.com/DaiShiResearch/TransNeXt) | Apache-2.0 |
| `mapping/models/Swin-Transformer-main/` | [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `NAM-CXR-light/` | NAMLab (Zheng et al., IEEE TIP 2021) | see its LICENSE |
| CDM / Mapping | CARD / LaDiNE lineage | MIT (`LICENSE`) |
