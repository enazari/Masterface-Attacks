"""
CFP-specific preprocessing for RetinaFace detector.

This module provides image preprocessing specifically designed for the CFP dataset
when using RetinaFace detector. The preprocessing adds gray margins and resizes
images to improve face detection on CFP's variable-sized images.

This preprocessing is ONLY used for CFP dataset + RetinaFace detector combination.
"""

import numpy as np
import cv2


def resize_with_padding(
    img: np.ndarray,
    target_size: int = 250,
    margin: int = 100,
    fill_color: int = 128
) -> tuple:
    """
    Resize image to target_size x target_size with gray padding, maintaining aspect ratio.
    
    This preprocessing is specifically designed for CFP dataset with RetinaFace detector.
    It improves detection by:
    1. Adding generous gray margins around the original image
    2. Resizing the margined image to fit within target_size x target_size
    3. Centering the resized image in a target_size x target_size canvas
    
    The function returns coordinate transformation parameters to map detected
    landmarks back to the original image coordinates.
    
    Args:
        img: Input image (H, W, C) in RGB format, uint8
        target_size: Target size for the output square image (default: 250)
        margin: Margin size in pixels to add around the image (default: 100)
        fill_color: Gray value for padding (0-255, default: 128)
    
    Returns:
        Tuple of (img_padded, scale, x_offset, y_offset):
        - img_padded: Preprocessed image of size (target_size, target_size, 3)
        - scale: Scaling factor applied to the image
        - x_offset: X offset to map from padded to original coordinates
        - y_offset: Y offset to map from padded to original coordinates
        
    Example:
        To transform coordinates from padded image back to original:
        ```
        img_padded, scale, x_off, y_off = resize_with_padding(img)
        # After detection on img_padded:
        bbox_original = (bbox_padded - [x_off, y_off, x_off, y_off]) / scale
        landmarks_original = (landmarks_padded - [x_off, y_off]) / scale
        ```
    """
    h, w = img.shape[:2]
    
    # Add gray margin around the original image
    img_with_margin = np.full((h + 2 * margin, w + 2 * margin, 3), fill_color, dtype=np.uint8)
    img_with_margin[margin:margin+h, margin:margin+w] = img
    
    # Resize the image with margin to fit within target_size x target_size
    h_margined, w_margined = img_with_margin.shape[:2]
    scale = target_size / max(h_margined, w_margined)
    new_h, new_w = int(h_margined * scale), int(w_margined * scale)
    
    img_resized = cv2.resize(img_with_margin, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Create final image with gray background
    img_padded = np.full((target_size, target_size, 3), fill_color, dtype=np.uint8)
    
    # Center the resized image
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    
    img_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = img_resized
    
    # Calculate the effective scale from original image to final padded image
    # The original image area starts at (margin, margin) in img_with_margin
    # After resizing, it's scaled by 'scale' and offset by (x_offset, y_offset)
    effective_scale = scale
    effective_x_offset = x_offset + margin * scale
    effective_y_offset = y_offset + margin * scale
    
    return img_padded, effective_scale, effective_x_offset, effective_y_offset

