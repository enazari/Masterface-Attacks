"""On-demand fetching of face-mapper weight files.

Each loader calls `ensure_weights(<short_name>)` before reading from disk.
- AdaFace IR101/ViT: auto-downloaded from HuggingFace if missing.
- ArcFace/CosFace:   no scriptable upstream URL — raises with manual instructions.
- FaceNet *:         not handled here; keras_facenet self-caches in ~/.keras-facenet/.
"""

import os
import sys
import urllib.request


_HF_URLS = {
    "adaface_ir101": (
        os.path.join("data", "weights", "adaface_ir101", "model.safetensors"),
        "https://huggingface.co/minchul/cvlface_adaface_ir101_webface12m/resolve/main/model.safetensors",
    ),
    "adaface_vit": (
        os.path.join("data", "weights", "adaface_vit", "model.safetensors"),
        "https://huggingface.co/minchul/cvlface_adaface_vit_base_webface4m/resolve/main/model.safetensors",
    ),
}

_MANUAL = {
    "arcface": {
        "path": os.path.join("data", "weights", "arcface", "backbone.pth"),
        "subfolder": "ms1mv3_arcface_r100_fp16",
    },
    "cosface": {
        "path": os.path.join("data", "weights", "cosface", "backbone.pth"),
        "subfolder": "glint360k_cosface_r100_fp16_0.1",
    },
}


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[weights] downloading {url}\n           -> {dest}", file=sys.stderr)
    urllib.request.urlretrieve(url, dest)


def ensure_weights(short_name: str) -> None:
    """Ensure weights for `short_name` are on disk; download or raise as needed."""
    if short_name in _HF_URLS:
        dest, url = _HF_URLS[short_name]
        if not os.path.exists(dest):
            _download(url, dest)
        return

    if short_name in _MANUAL:
        path = _MANUAL[short_name]["path"]
        if os.path.exists(path):
            return
        sub = _MANUAL[short_name]["subfolder"]
        raise FileNotFoundError(
            f"Missing {short_name} weights: {path}\n"
            f"\n"
            f"InsightFace publishes these via a OneDrive folder, not a direct URL.\n"
            f"To install:\n"
            f"  1. Open  https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch\n"
            f"  2. Follow the README link to the OneDrive folder of pretrained models.\n"
            f"  3. Download  {sub}/backbone.pth  and save it as  {path}\n"
        )
