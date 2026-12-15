# TGCNet

**TGCNet** (*Texture-Guided Conditional Network*): a minimum runnable pipeline for tuberculosis (TB) chest X-ray classification.

The method keeps a LaDiNE-style nested diffusion ensemble and adds:

1. a **TransNeXt** visual backbone with hierarchical Mapping guides;
2. a **lung-guided crop** input (HER-Seg lung box);
3. a sixth **texture** Conditional Diffusion Model (CDM) guided by NAM-light **WLD-144**;
4. a frozen **one-sided (upward) correction** fusion rule: texture is the base decision; the visual ensemble may correct Normal→TB only (`visual_mass=0.5`).

This repository contains **only the main training / testing / fusion pipeline**. Probe, control, evidence-chain, and five-fold CV orchestration are not included.

## What this repo trains

1. **Backbone** (`mapping/train_transformer.py`) — TransNeXt-Tiny (default), ViT-B/16, or Swin-T on 224×224 grayscale CXR.
2. **Mapping MLPs** (`mapping/train_mapping.py`) — one frozen MLP per visual CDM route.
3. **Visual CDMs** (`diffusion/`) — five CARD-style routes (`mlp_idx` 0–4).
4. **Texture CDM** (optional sixth route) — route 3 guided by a frozen `TextureClassifier` on NAM WLD-144.

Official evaluation protocol (do not change): `testing.batch_size=70`, Monte-Carlo trials `mc_trials=20`, train seed `4444`, probability temperature \(T=0.1737\).

## Layout

```
mapping/                 backbone, Mapping MLPs, TextureClassifier
mapping/inspect_layer/   probability conversion + six-route fusion
diffusion/               CDM train / test, configs, launchers
NAM-CXR-light/           NAMLab Linux sources (WLD-144 extractor)
docs/protocol.md         locked hyperparameters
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

## Phase 1 — visual IRA (full image)

```bash
source env.sh
# TransNeXt full (backbone → mapping → 5 CDMs)
bash $TGCNET/diffusion/training_scripts/run_transnext_full.sh
# or ViT
bash $TGCNET/diffusion/training_scripts/run_vit_full.sh

# write trained_diffusion_ckpt_path into the yml, then test
STAGE=integrate bash $TGCNET/diffusion/training_scripts/run_transnext_full.sh
BACKBONE=transnext DEVICE=0 TEST_SEED=42 \
  bash $TGCNET/diffusion/training_scripts/test_phase1_backbone.sh
```

Crop arm (TransNeXt + HER-Seg crop, separate weight dirs):

```bash
bash $TGCNET/diffusion/training_scripts/run_transnext_crop.sh
```

GPU pools: `BACKBONE_DEVICE`, `MAPPING_GPUS`, `DIFFUSION_GPUS`. Each CDM occupies ~10 GB.

## Texture CDM (optional sixth route)

1. Build NAM-CXR-light (`NAM-CXR-light/README.md`) and export WLD-144 to  
   `mapping/features/nam_cxr_light_wld144/{training,validation,testing}.npz`  
   (keys: `lbp`, `labels`, `paths`).
2. Train the frozen texture MLP:

```bash
$PYTHON mapping/train_texture.py \
  --feature-dir $TGCNET/mapping/features/nam_cxr_light_wld144 \
  --output $TGCNET/mapping/models/texture/seed_4444/best.pth \
  --seed 4444
```

3. Train Texture CDM (`mlp_idx=3`) on crop images:

```bash
source env.sh
bash $TGCNET/diffusion/training_scripts/train_texture_cdm.sh
```

`NAM_FEATURE_DIR` and `TEXTURE_CKPT` override config paths.

## Six-route fusion (TGCNet default)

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

## Third-party code

| Path | Source | License |
|------|--------|---------|
| `mapping/models/TransNeXt-main/` | [TransNeXt](https://github.com/DaiShiResearch/TransNeXt) | Apache-2.0 |
| `mapping/models/Swin-Transformer-main/` | [Swin Transformer](https://github.com/microsoft/Swin-Transformer) | MIT |
| `NAM-CXR-light/` | NAMLab (Zheng et al., IEEE TIP 2021) | see its LICENSE |
| CDM / Mapping | CARD / LaDiNE lineage | MIT (`LICENSE`) |
