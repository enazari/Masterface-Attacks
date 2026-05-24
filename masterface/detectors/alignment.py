"""
ArcFace Alignment Module

Provides proper ArcFace alignment using 5 facial landmarks with similarity transformation.
Follows the official InsightFace/ArcFace implementation exactly.
"""

import numpy as np
import cv2

try:
    from skimage import transform as trans
except ImportError:
    raise ImportError(
        "scikit-image is required for ArcFace alignment. Install with: pip install scikit-image"
    )


# Standard ArcFace reference points for 112x112 images
# These are the exact reference points from InsightFace/ArcFace implementation
# Order: left_eye, right_eye, nose, left_mouth, right_mouth
arcface_src = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32
)

# Expand to match the shape expected by estimate_norm
arcface_src = np.expand_dims(arcface_src, axis=0)

ARCFACE_OUTPUT_SIZE = 112


def estimate_norm(lmk: np.ndarray, image_size: int = 112, mode: str = 'arcface') -> tuple:
    """
    Estimate similarity transformation matrix following InsightFace implementation.
    
    Args:
        lmk: Landmarks array with shape (5, 2)
        image_size: Output image size (default: 112)
        mode: Alignment mode (default: 'arcface')
    
    Returns:
        Tuple of (transformation_matrix, pose_index)
    """
    assert lmk.shape == (5, 2), f"Landmarks must have shape (5, 2), got {lmk.shape}"
    
    tform = trans.SimilarityTransform()
    lmk_tran = np.insert(lmk, 2, values=np.ones(5), axis=1)
    min_M = []
    min_index = []
    min_error = float('inf')
    
    if mode == 'arcface':
        assert image_size == 112, "ArcFace mode only supports 112x112 output"
        src = arcface_src
    else:
        raise ValueError(f"Unsupported mode: {mode}. Only 'arcface' is supported.")
    
    # Try all source templates and pick the one with minimum error
    for i in np.arange(src.shape[0]):
        tform.estimate(lmk, src[i])
        M = tform.params[0:2, :]
        results = np.dot(M, lmk_tran.T)
        results = results.T
        error = np.sum(np.sqrt(np.sum((results - src[i])**2, axis=1)))
        
        if error < min_error:
            min_error = error
            min_M = M
            min_index = i
    
    return min_M, min_index


def align_face_arcface(img: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """
    Align face using ArcFace standard alignment with 5 landmarks.
    Follows the official InsightFace implementation exactly.
    
    Args:
        img: Input image (H, W, C) in RGB format, uint8
        landmarks: Array of 5 facial landmarks with shape (5, 2)
                   Order: [left_eye, right_eye, nose, left_mouth, right_mouth]
                   Each landmark is [x, y] coordinates
    
    Returns:
        Aligned face image (112, 112, C) in RGB format, uint8
    
    Raises:
        ValueError: If landmarks are missing or invalid
    """
    # Validate landmarks
    if landmarks is None or landmarks.shape != (5, 2):
        raise ValueError(
            f"Invalid landmarks: expected shape (5, 2), got {landmarks.shape if landmarks is not None else None}. "
            "All 5 landmarks (left_eye, right_eye, nose, left_mouth, right_mouth) must be present."
        )
    
    # Check for NaN or invalid values
    if np.any(np.isnan(landmarks)) or np.any(np.isinf(landmarks)):
        raise ValueError("Landmarks contain NaN or Inf values. All 5 landmarks must be valid.")
    
    # Ensure landmarks are float32
    landmarks = landmarks.astype(np.float32)
    
    # Estimate similarity transformation matrix using InsightFace method
    M, pose_index = estimate_norm(landmarks, image_size=ARCFACE_OUTPUT_SIZE, mode='arcface')
    
    if M is None or len(M) == 0:
        raise ValueError("Failed to compute similarity transformation matrix. Check landmark quality.")
    
    # Apply transformation using cv2.warpAffine (same as InsightFace's norm_crop)
    aligned_face = cv2.warpAffine(
        img,
        M,
        (ARCFACE_OUTPUT_SIZE, ARCFACE_OUTPUT_SIZE),
        borderValue=0.0
    )
    
    return aligned_face

