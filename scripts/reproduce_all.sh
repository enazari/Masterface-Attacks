#!/bin/bash
# Reproduce every paper experiment in order. Switches conda env per model
# (FaceNet variants use the TensorFlow env; everything else uses PyTorch).
#
# Usage:
#     ./scripts/reproduce_all.sh
#
# Time: ~10-20 hours on a single RTX 3090.

set +e   # keep going on individual failures

source "$(conda info --base)/etc/profile.d/conda.sh"

run_config() {
    local cfg_path="$1"
    local name
    name=$(basename "${cfg_path}" .yaml)

    local model_name
    model_name=$(grep -E "^model_name:" "${cfg_path}" | sed -E 's/^model_name:\s*//' | tr -d ' ')

    if [[ "${model_name}" == *"facenet"* ]]; then
        conda activate master_facenet
    else
        conda activate master
    fi

    echo "=========================================="
    echo "Running: ${name}  (env: ${CONDA_DEFAULT_ENV})"
    echo "=========================================="
    python run.py --config "${name}"

    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    python -c "import tensorflow as tf; tf.keras.backend.clear_session()" 2>/dev/null || true
    sleep 2
}

for section in headline jt_attack beatles; do
    echo ""
    echo ">>> Section: ${section}"
    for cfg in configs/${section}/*.yaml; do
        run_config "${cfg}"
    done
done

echo ""
echo "=========================================="
echo "All paper experiments processed."
echo "Results under: results/"
echo "=========================================="
