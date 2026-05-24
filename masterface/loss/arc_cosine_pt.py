import torch
import torch.nn.functional as F
import math

def arc_cosine_distance(y_true, y_pred):
    """
    Calculates the angular distance (arc cosine) between two tensors.

    Angular Distance = arccos(Cosine Similarity)
    """
    # Ensure inputs are tensors
    if not isinstance(y_true, torch.Tensor):
        y_true = torch.tensor(y_true, dtype=y_pred.dtype, device=y_pred.device)
    if not isinstance(y_pred, torch.Tensor):
        y_pred = torch.tensor(y_pred, dtype=y_true.dtype, device=y_true.device)

    # Normalize the vectors
    y_true_normalized = F.normalize(y_true, p=2, dim=-1)
    y_pred_normalized = F.normalize(y_pred, p=2, dim=-1)

    # Calculate cosine similarity
    cosine_similarity = torch.sum(y_true_normalized * y_pred_normalized, dim=-1)

    # Clamp the similarity to the valid range [-1, 1] for acos
    cosine_similarity_clamped = torch.clamp(cosine_similarity, min=-1.0, max=1.0)

    # Calculate arc cosine distance (angle in radians)
    angle = torch.acos(cosine_similarity_clamped)

    # Optional: Convert to degrees if needed
    # angle = angle * (180.0 / math.pi)

    return angle 