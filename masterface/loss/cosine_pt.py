import torch
import torch.nn.functional as F

def cosine_distance(y_true, y_pred):
    """
    Calculates the cosine distance between two tensors.

    Cosine Distance = 1 - Cosine Similarity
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

    # Calculate cosine distance (ensure value is non-negative)
    distance = 1.0 - cosine_similarity
    distance = torch.clamp(distance, min=0.0) # Clamp to avoid potential small negative values due to precision

    return distance