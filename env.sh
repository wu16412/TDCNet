# TDCNet environment. Copy and edit, then: source env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TDCNET="${TDCNET:-$ROOT}"
# Backward-compatible alias used by older shell scripts
export IRTCN="${IRTCN:-$TDCNET}"
export DATA_DIR="${DATA_DIR:-$TDCNET/data/TB_Chest_Radiography_Database}"
export CROP_DIR="${CROP_DIR:-$TDCNET/data/TB_Chest_Radiography_Database_HERSEG_CROP}"
export PYTHON="${PYTHON:-python}"
export SEED="${SEED:-4444}"
export PREPROCESS="${PREPROCESS:-grayscaled}"
export NAM_FEATURE_DIR="${NAM_FEATURE_DIR:-$TDCNET/mapping/features/nam_cxr_light_wld144}"
export TEXTURE_CKPT="${TEXTURE_CKPT:-$TDCNET/mapping/models/texture/seed_${SEED}/best.pth}"

echo "[env] TDCNET=$TDCNET"
echo "[env] DATA_DIR=$DATA_DIR"
echo "[env] CROP_DIR=$CROP_DIR"
echo "[env] PYTHON=$PYTHON"
