"""Face mapper registry.

Configs reference models by short name (e.g., `model_name: cosface`). The
registry maps that short name to the module path + class. Imports are
lazy because PyTorch-based and TensorFlow-based models live in different
conda envs and can't import each other.
"""
import importlib

_REGISTRY = {
    # short name        -> (module path, class name)
    "arcface":       ("masterface.models.arcface",       "ArcfaceR100FromInsightface"),
    "cosface":       ("masterface.models.cosface",       "CosfaceR100FromInsightface"),
    "adaface_ir101": ("masterface.models.adaface_ir101", "AdafaceIr101Webface12mFromCvlface"),
    "adaface_vit":   ("masterface.models.adaface_vit",   "AdafaceVitBaseWebface4mFromCvlface"),
    "facenet_casia": ("masterface.models.facenet_casia", "FacenetTrainedOnCasia"),
    "facenet_vgg2":  ("masterface.models.facenet_vgg2",  "FacenetTrainedOnVggface2"),
}

REGISTRY = sorted(_REGISTRY.keys())


def get_model_class(name: str):
    """Return the face-mapper class for a short config name.

    The class's module is imported on demand, so models that depend on
    a different conda env (e.g., FaceNet vs PyTorch) don't break the
    registry import in the env they're not used in.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {REGISTRY}"
        )
    module_path, class_name = _REGISTRY[name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)
