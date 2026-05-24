#!/bin/bash
# Download model weights for the six face mappers.
#
# Auto-downloads where a direct URL exists:
#   - adaface_ir101, adaface_vit:  HuggingFace (CVLface) as model.safetensors
#   - facenet_casia, facenet_vgg2: keras_facenet auto-cache (~/.keras-facenet/)
#
# Manual (InsightFace publishes only via a OneDrive/Baidu folder):
#   - arcface, cosface
#
# Format note: CVLface migrated from .pt to .safetensors on HuggingFace. The
# AdaFace loaders read .safetensors directly; any pre-existing model.pt is
# kept on disk for reference but no longer loaded.
#
# Usage:
#     ./scripts/download_weights.sh

set -e

WEIGHTS_DIR="${WEIGHTS_DIR:-data/weights}"
mkdir -p "${WEIGHTS_DIR}"/{arcface,cosface,adaface_ir101,adaface_vit}

# -------------------------------------------------------------------
# 1) CVLface AdaFace IR101 + ViT  (HuggingFace, safetensors)
# -------------------------------------------------------------------
declare -A CVLFACE_HF
CVLFACE_HF[adaface_ir101]="minchul/cvlface_adaface_ir101_webface12m"
CVLFACE_HF[adaface_vit]="minchul/cvlface_adaface_vit_base_webface4m"

for name in adaface_ir101 adaface_vit; do
    repo="${CVLFACE_HF[$name]}"
    out="${WEIGHTS_DIR}/${name}/model.safetensors"
    if [[ -f "$out" ]]; then
        echo "[skip] $out already present"
    else
        echo "[get]  $out  <-  hf://${repo}/model.safetensors"
        curl -fL --retry 3 -o "$out" \
            "https://huggingface.co/${repo}/resolve/main/model.safetensors"
    fi
done

# -------------------------------------------------------------------
# 2) FaceNet (keras_facenet auto-downloads to ~/.keras-facenet/)
# -------------------------------------------------------------------
if python -c "import keras_facenet" 2>/dev/null; then
    python - <<'PY'
from keras_facenet import FaceNet
for key in ("20180408-102900", "20180402-114759"):
    print(f"[get]  ~/.keras-facenet/{key}/  via keras_facenet")
    FaceNet(key=key)
PY
else
    echo "[warn] keras_facenet not installed in the active env."
    echo "       Activate master_facenet (or 'pip install keras_facenet') and rerun"
    echo "       to trigger the FaceNet auto-downloads."
fi

# -------------------------------------------------------------------
# 3) InsightFace ArcFace / CosFace — manual only
# -------------------------------------------------------------------
cat <<'EOF'

[manual] arcface + cosface (InsightFace) — no scriptable direct URL.
  Where to look:
    1. README:  https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch
       Section: "Pretrained Models" / "All models can be found in here"
    2. The README links a OneDrive folder (preferred outside CN) and a
       Baidu Yun Pan folder (access code: e8pw).
    3. From that folder, download:
         ms1mv3_arcface_r100_fp16/backbone.pth         -> data/weights/arcface/backbone.pth
         glint360k_cosface_r100_fp16_0.1/backbone.pth  -> data/weights/cosface/backbone.pth

EOF
