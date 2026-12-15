# TGCNet environment. Copy and edit, then: source env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TGCNET="${TGCNET:-$ROOT}"
# Backward-compatible alias used by older shell scripts
export IRTCN="${IRTCN:-$TGCNET}"
export DATA_DIR="${DATA_DIR:-$TGCNET/data/TB_Chest_Radiography_Database}"
export CROP_DIR="${CROP_DIR:-$TGCNET/data/TB_Chest_Radiography_Database_HERSEG_CROP}"
export PYTHON="${PYTHON:-python}"
export SEED="${SEED:-4444}"
export PREPROCESS="${PREPROCESS:-grayscaled}"
export NAM_FEATURE_DIR="${NAM_FEATURE_DIR:-$TGCNET/mapping/features/nam_cxr_light_wld144}"
export TEXTURE_CKPT="${TEXTURE_CKPT:-$TGCNET/mapping/models/texture/seed_${SEED}/best.pth}"

echo "[env] TGCNET=$TGCNET"
echo "[env] DATA_DIR=$DATA_DIR"
echo "[env] CROP_DIR=$CROP_DIR"
echo "[env] PYTHON=$PYTHON"
