"""Helpers for locating YAML configs and constructing result paths."""
import os
from datetime import datetime

CONFIGS_DIR = "configs"
RESULTS_DIR = "results"


def find_config(name: str) -> str:
    """Locate `<name>.yaml` under any subdirectory of `configs/`.

    Args:
        name: short config name (filename without .yaml).

    Returns:
        Path to the config file.

    Raises:
        FileNotFoundError: if no file matches.
    """
    target = f"{name}.yaml"
    for root, _, files in os.walk(CONFIGS_DIR):
        if target in files:
            return os.path.join(root, target)
    raise FileNotFoundError(
        f"Config '{name}' not found under {CONFIGS_DIR}/. "
        f"Run: ls {CONFIGS_DIR}/*/ | grep {name}"
    )


def build_result_dir(mode: str, model_name: str, threshold_type: str,
                     detector: str = None) -> str:
    """Construct a descriptive results directory path for an experiment run.

    Examples:
        masterface_cosface_far001_from_below_mtcnn_davidsandberg_2026-05-18_10-30-45
        jt-attack_arcface_far001_from_below_2026-05-18_10-32-12

    Args:
        mode: "masterface" or "jt-attack".
        model_name: short model name from the config (e.g., "cosface").
        threshold_type: value of `use_threshold_type` (e.g., "far001_from_below").
        detector: detector name for masterface mode; ignored for jt-attack.

    Returns:
        Absolute-or-relative path under `results/`.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if mode == "masterface":
        if detector is None:
            raise ValueError("detector is required for masterface mode")
        name = f"masterface_{model_name}_{threshold_type}_{detector}_{timestamp}"
    elif mode == "jt-attack":
        name = f"jt-attack_{model_name}_{threshold_type}_{timestamp}"
    else:
        raise ValueError(f"Unknown mode '{mode}'. Expected 'masterface' or 'jt-attack'.")
    return os.path.join(RESULTS_DIR, name)
