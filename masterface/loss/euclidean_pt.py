import torch
import torch.nn.functional as F

def euclidean_distance(y_true, y_pred):
    # Ensure inputs are tensors
    if not isinstance(y_true, torch.Tensor):
        y_true = torch.tensor(y_true, dtype=y_pred.dtype, device=y_pred.device)
    if not isinstance(y_pred, torch.Tensor):
        y_pred = torch.tensor(y_pred, dtype=y_true.dtype, device=y_true.device)

    squared_diff = torch.sum(torch.square(y_pred - y_true), dim=-1)
    distance = torch.sqrt(torch.clamp(squared_diff, min=1e-12)) # Add epsilon for stability
    return distance 