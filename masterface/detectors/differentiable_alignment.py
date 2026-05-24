"""
Differentiable Alignment Module for Phase 2 Optimization.

Provides a differentiable approximation of the RetinaFace + ArcFace alignment
pipeline using PyTorch's grid_sample. This allows gradients to flow through
the spatial transformation during adversarial optimization, so perturbations
survive the evaluation pipeline's re-alignment step.

Without this module, adversarial perturbations optimized on pre-aligned images
are destroyed when the evaluation pipeline re-aligns the image using a
non-identity similarity transform (rotation + scale + translation).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def infer_normalization_params(normalizer_fn, unnormalizer_fn):
    """
    Infer linear normalization parameters by probing the norm/unnorm functions.

    Assumes both functions are affine transformations on pixel values.

    Args:
        normalizer_fn: Function mapping [0,255] float images to normalized range
        unnormalizer_fn: Function mapping normalized images back to [0,255] range

    Returns:
        dict with keys: unnorm_scale, unnorm_bias, norm_scale_per_pixel, norm_bias
    """
    probe_zero = np.zeros((1, 1, 1, 3), dtype=np.float32)
    probe_one = np.ones((1, 1, 1, 3), dtype=np.float32)
    probe_255 = np.full((1, 1, 1, 3), 255.0, dtype=np.float32)

    # Unnormalization: unnorm(x) = x * unnorm_scale + unnorm_bias
    unnorm_zero = float(unnormalizer_fn(probe_zero).flatten()[0])
    unnorm_one = float(unnormalizer_fn(probe_one).flatten()[0])
    unnorm_scale = unnorm_one - unnorm_zero
    unnorm_bias = unnorm_zero

    # Normalization: norm(x) = x * a + b, where x is in [0,255]
    norm_zero = float(normalizer_fn(probe_zero).flatten()[0])
    norm_255 = float(normalizer_fn(probe_255).flatten()[0])
    norm_scale_per_pixel = (norm_255 - norm_zero) / 255.0
    norm_bias = norm_zero

    return {
        'unnorm_scale': unnorm_scale,
        'unnorm_bias': unnorm_bias,
        'norm_scale_per_pixel': norm_scale_per_pixel,
        'norm_bias': norm_bias,
    }


def precompute_eval_alignment_matrix(source_face_normalized, unnormalizer_fn,
                                      img_size, margin):
    """
    Precompute the alignment matrix M that the evaluation pipeline applies.

    Mirrors the exact code path in ImageUtils.detect_and_extract_face() for
    the 'retinaface' detector (image_utils.py lines 156-194), but returns M
    instead of applying the warp.

    Args:
        source_face_normalized: Pre-aligned normalized source face (H,W,C) or (1,H,W,C)
        unnormalizer_fn: Function to convert normalized image to [0,255] range
        img_size: Image size (e.g., 112)
        margin: RetinaFace margin parameter (pixels of padding)

    Returns:
        M: 2x3 numpy array (the ArcFace similarity transform matrix)

    Raises:
        ValueError: If RetinaFace cannot detect a face in the source image
    """
    from masterface.utils.image_utils import ImageUtils
    from masterface.detectors.cfp_preprocessing import resize_with_padding
    from masterface.detectors.retinaface import RetinaFaceDetector
    from masterface.detectors.alignment import estimate_norm

    # Unnormalize to [0, 255] uint8
    source_np = np.array(source_face_normalized).reshape(img_size, img_size, 3)
    img_unnorm = unnormalizer_fn(source_np)
    img_uint8 = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(img_unnorm)

    # Apply padding (same as detect_and_extract_face)
    if margin > 0:
        img_padded, scale, x_offset, y_offset = resize_with_padding(
            img_uint8, target_size=250, margin=margin
        )
    else:
        img_padded = img_uint8
        scale = 1.0
        x_offset = 0.0
        y_offset = 0.0

    # Run RetinaFace
    detector = RetinaFaceDetector()
    bbox, landmarks_padded, conf = detector.detect_face(img_padded)

    # Transform landmarks back to original coordinates
    if margin > 0:
        landmarks_original = (landmarks_padded - np.array([x_offset, y_offset])) / scale
    else:
        landmarks_original = landmarks_padded

    # Estimate the similarity transform matrix (without applying it)
    M, pose_index = estimate_norm(landmarks_original.astype(np.float32), image_size=112)

    return M


class DifferentiableAlignmentTransform(nn.Module):
    """
    Differentiable spatial transform using a precomputed OpenCV affine matrix.
    Replaces cv2.warpAffine with torch.nn.functional.grid_sample for gradient flow.
    """

    def __init__(self, M_cv, input_size=112, output_size=112,
                 padding_mode='zeros', align_corners=True):
        """
        Args:
            M_cv: OpenCV 2x3 affine matrix (forward: source pixels -> dest pixels)
            input_size: Input image size (assumes square)
            output_size: Output image size (assumes square)
            padding_mode: 'zeros' matches cv2.warpAffine(borderValue=0.0)
            align_corners: Align corners for grid_sample
        """
        super().__init__()

        theta = self._cv2_M_to_pytorch_theta(
            M_cv, input_size, input_size, output_size, output_size
        )
        self.register_buffer('theta', theta)
        self.output_size = output_size
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    @staticmethod
    def _cv2_M_to_pytorch_theta(M_cv, input_h, input_w, output_h, output_w):
        """
        Convert OpenCV 2x3 affine matrix to PyTorch theta for affine_grid.

        OpenCV warpAffine: for each output pixel (x_dst, y_dst), samples input
        at M^{-1} * [x_dst, y_dst, 1]^T (pixel coordinates).

        PyTorch affine_grid: theta maps normalized output coords [-1,1] to
        normalized input coords [-1,1].

        Conversion: theta_3x3 = N_src @ inv(M_cv_3x3) @ inv(N_dst)
        where N maps pixel coords to [-1,1] normalized coords.
        """
        M_cv_3x3 = np.eye(3, dtype=np.float64)
        M_cv_3x3[:2, :] = M_cv

        N_src = np.array([
            [2.0 / (input_w - 1),  0.0,                  -1.0],
            [0.0,                   2.0 / (input_h - 1),  -1.0],
            [0.0,                   0.0,                    1.0]
        ], dtype=np.float64)

        N_dst = np.array([
            [2.0 / (output_w - 1), 0.0,                   -1.0],
            [0.0,                   2.0 / (output_h - 1),  -1.0],
            [0.0,                   0.0,                    1.0]
        ], dtype=np.float64)

        N_dst_inv = np.linalg.inv(N_dst)
        M_cv_inv = np.linalg.inv(M_cv_3x3)

        theta_3x3 = N_src @ M_cv_inv @ N_dst_inv
        theta = theta_3x3[:2, :]

        return torch.tensor(theta, dtype=torch.float32).unsqueeze(0)  # (1, 2, 3)

    def forward(self, x):
        """
        Apply the precomputed affine transform differentiably.

        Args:
            x: Tensor of shape (B, C, H, W)
        Returns:
            Transformed tensor of shape (B, C, output_size, output_size)
        """
        B = x.shape[0]
        theta = self.theta.expand(B, -1, -1)

        grid = F.affine_grid(
            theta,
            [B, x.shape[1], self.output_size, self.output_size],
            align_corners=self.align_corners
        )

        warped = F.grid_sample(
            x, grid,
            mode='bilinear',
            padding_mode=self.padding_mode,
            align_corners=self.align_corners
        )

        return warped


class DifferentiablePreprocessPipeline(nn.Module):
    """
    Full differentiable pipeline simulating the evaluation path:
    unnormalize -> clamp[0,255] -> warpAffine(M) -> normalize.

    This replaces the non-differentiable path in reconstruct_embedding()
    for the purpose of optimization gradient flow.
    """

    def __init__(self, M_eval, unnorm_scale, unnorm_bias,
                 norm_scale_per_pixel, norm_bias,
                 input_size=112, output_size=112):
        """
        Args:
            M_eval: 2x3 OpenCV affine matrix from precomputed alignment
            unnorm_scale: Scale for unnormalization (e.g., 127.5)
            unnorm_bias: Bias for unnormalization (e.g., 127.5)
            norm_scale_per_pixel: Scale for normalization per pixel (e.g., 1/127.5)
            norm_bias: Bias for normalization (e.g., -1.0)
            input_size: Input image size
            output_size: Output image size after alignment
        """
        super().__init__()

        self.warp = DifferentiableAlignmentTransform(
            M_eval, input_size, output_size
        )

        self.register_buffer('unnorm_scale', torch.tensor(unnorm_scale, dtype=torch.float32))
        self.register_buffer('unnorm_bias', torch.tensor(unnorm_bias, dtype=torch.float32))
        self.register_buffer('norm_scale', torch.tensor(norm_scale_per_pixel, dtype=torch.float32))
        self.register_buffer('norm_bias', torch.tensor(norm_bias, dtype=torch.float32))

    def forward(self, x):
        """
        Args:
            x: Normalized image tensor (B, C, H, W) in model's normalized range
        Returns:
            Re-aligned and re-normalized tensor (B, C, H, W)
        """
        # Unnormalize to [0, 255] range
        x = x * self.unnorm_scale + self.unnorm_bias

        # Clamp to [0, 255] (simulates uint8 conversion; gradient is zero outside)
        x = torch.clamp(x, 0.0, 255.0)

        # Apply differentiable alignment transform
        x = self.warp(x)

        # Normalize back to model's range
        x = x * self.norm_scale + self.norm_bias

        return x
