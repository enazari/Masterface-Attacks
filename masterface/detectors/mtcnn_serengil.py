"""
MTCNN detector implementing Sefik Ilkin Serengil's DeepFace alignment strategy.

This detector replicates the DeepFace library's MTCNN preprocessing pipeline:
- Eye-based rotation to align faces horizontally
- Proportional margins (50% expansion)
- Coordinate projection through rotation transformation
- Cubic interpolation for high-quality resizing

Reference: https://github.com/serengil/deepface
"""

import numpy as np
import cv2
from mtcnn.mtcnn import MTCNN


class MTCNNSerengilDetector:
    """
    MTCNN detector implementing DeepFace/Serengil's eye-based face alignment.
    
    Key features:
    - Swaps eye keypoints for person's perspective
    - Expands bounding box by 50% in each dimension
    - Rotates face based on eye angle to make eyes horizontal
    - Projects coordinates through rotation transformation
    - Uses cubic interpolation for high quality
    """
    
    def __init__(self, margin_percent=0.5, minsize=20, threshold=None, factor=0.709):
        """
        Initialize the MTCNN Serengil detector.
        
        Args:
            margin_percent (float): Proportional margin (0.5 = 50% expansion)
            minsize (int): Minimum size of face (default: 20)
            threshold (list): Three steps' threshold (default: [0.6, 0.7, 0.7])
            factor (float): Scale factor (default: 0.709)
        """
        # Note: The mtcnn.mtcnn.MTCNN library uses default parameters
        # We store custom parameters but use the library's defaults
        self.minsize = minsize
        self.threshold = threshold if threshold is not None else [0.6, 0.7, 0.7]
        self.factor = factor
        self.margin_percent = margin_percent
        
        # Initialize MTCNN detector with default parameters
        self.detector = MTCNN()
    
    def detect_and_align_face(self, img, target_size=160):
        """
        Detect face and apply DeepFace alignment strategy.
        
        Args:
            img: Input image (H, W, C) in RGB format, uint8 or float
            target_size: Target size for output face (default: 160)
        
        Returns:
            Aligned face image of shape (target_size, target_size, 3), uint8
        
        Raises:
            ValueError: If no face detected or detection fails
        """
        # Ensure uint8 for MTCNN
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Step 1: MTCNN detection
        detections = self.detector.detect_faces(img_uint8)
        
        if not detections or len(detections) == 0:
            raise ValueError("No face detected by MTCNN Serengil detector")
        
        # Use highest confidence detection
        detection = max(detections, key=lambda d: d['confidence'])
        box = detection['box']  # [x, y, w, h]
        keypoints = detection['keypoints']
        
        # Step 2: Swap eye keypoints (DeepFace convention)
        left_eye, right_eye = self._swap_eye_keypoints(keypoints)
        
        # Step 3: Compute proportional margins
        x, y, w, h = box
        relative_x = int(self.margin_percent * w)
        relative_y = int(self.margin_percent * h)
        
        # Step 4: Extract sub-image with margin and padding
        sub_img = self._extract_sub_image_with_margin(
            img_uint8, x, y, w, h, relative_x, relative_y
        )
        
        # Step 5: Compute rotation angle from eyes
        angle = self._compute_eye_angle(left_eye, right_eye)
        
        # Step 6: Rotate the expanded sub-image
        aligned_sub_img = self._rotate_image(sub_img, angle)
        
        # Step 7: Project original face rectangle into rotated coordinates
        facial_area = (relative_x, relative_y, relative_x + w, relative_y + h)
        projected_bbox = self._project_facial_area(
            facial_area, angle, aligned_sub_img.shape[:2]
        )
        
        # Step 8: Crop aligned face
        detected_face = self._crop_aligned_face(aligned_sub_img, projected_bbox)
        
        # Step 9: Resize to target size
        if detected_face.shape[0] == 0 or detected_face.shape[1] == 0:
            raise ValueError("Projected face area is empty after alignment")
        
        detected_face_resized = cv2.resize(
            detected_face,
            (target_size, target_size),
            interpolation=cv2.INTER_CUBIC
        )
        
        return detected_face_resized
    
    def _swap_eye_keypoints(self, keypoints):
        """
        Swap eye keypoints to person's perspective.
        
        MTCNN returns eyes from camera perspective, but DeepFace uses
        person's perspective (left eye is on person's left side).
        
        Args:
            keypoints: Dictionary with 'left_eye' and 'right_eye' keys
        
        Returns:
            Tuple of (left_eye, right_eye) from person's perspective
        """
        # Swap: camera's right is person's left
        left_eye = keypoints.get('right_eye')  # Person's left
        right_eye = keypoints.get('left_eye')  # Person's right
        
        return left_eye, right_eye
    
    def _extract_sub_image_with_margin(self, img, x, y, w, h, margin_x, margin_y):
        """
        Extract expanded sub-image with black padding if needed.
        
        Args:
            img: Input image
            x, y, w, h: Original bounding box
            margin_x, margin_y: Margin to add in each direction
        
        Returns:
            Sub-image with margins, potentially with black padding
        """
        img_h, img_w = img.shape[:2]
        
        x1 = x - margin_x
        y1 = y - margin_y
        x2 = x + w + margin_x
        y2 = y + h + margin_y
        
        # Check if expanded rectangle fits inside image
        if x1 >= 0 and y1 >= 0 and x2 <= img_w and y2 <= img_h:
            return img[y1:y2, x1:x2]
        
        # Need padding - create black canvas
        expanded_h = h + 2 * margin_y
        expanded_w = w + 2 * margin_x
        sub_img = np.zeros((expanded_h, expanded_w, 3), dtype=np.uint8)
        
        # Compute valid source region (clipped to image bounds)
        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(img_w, x2)
        src_y2 = min(img_h, y2)
        
        # Compute destination region in padded canvas
        dst_x1 = src_x1 - x1
        dst_y1 = src_y1 - y1
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)
        
        # Copy available pixels
        sub_img[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]
        
        return sub_img
    
    def _compute_eye_angle(self, left_eye, right_eye):
        """
        Compute rotation angle from eye positions.
        
        Args:
            left_eye: (x, y) tuple or None
            right_eye: (x, y) tuple or None
        
        Returns:
            Angle in degrees (0 if eyes are missing)
        """
        if left_eye is None or right_eye is None:
            return 0.0
        
        # Extract coordinates
        left_x, left_y = left_eye
        right_x, right_y = right_eye
        
        # Compute angle using arctan2
        angle = np.degrees(np.arctan2(left_y - right_y, left_x - right_x))
        
        return angle
    
    def _rotate_image(self, img, angle):
        """
        Rotate image around its center using cubic interpolation.
        
        Args:
            img: Input image
            angle: Rotation angle in degrees
        
        Returns:
            Rotated image with same dimensions
        """
        if abs(angle) < 0.01:  # Skip rotation for tiny angles
            return img
        
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        # Create rotation matrix (scale = 1.0)
        M = cv2.getRotationMatrix2D(center, angle, scale=1.0)
        
        # Rotate with cubic interpolation and black borders
        aligned_img = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        return aligned_img
    
    def _project_facial_area(self, facial_area, angle, size):
        """
        Project original face rectangle into rotated coordinate space.
        
        This is the key DeepFace operation: after rotating the expanded image,
        we need to find where the original face rectangle ended up.
        
        Args:
            facial_area: (x1, y1, x2, y2) in original sub_img coordinates
            angle: Rotation angle in degrees
            size: (height, width) of the rotated image
        
        Returns:
            Projected (x1, y1, x2, y2) in rotated coordinates
        """
        x1, y1, x2, y2 = facial_area
        
        # No projection needed if no rotation
        angle_abs = abs(angle) % 360
        if angle_abs < 0.01:
            return facial_area
        
        # Direction factor for rotation
        direction = 1 if angle >= 0 else -1
        angle_rad = np.radians(angle_abs)
        
        height, width = size
        
        # Compute center of facial area
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2
        
        # Translate to origin (center of image)
        x = x_center - width / 2
        y = y_center - height / 2
        
        # Apply rotation transformation
        x_new = x * np.cos(angle_rad) + y * direction * np.sin(angle_rad)
        y_new = -x * direction * np.sin(angle_rad) + y * np.cos(angle_rad)
        
        # Translate back
        x_new += width / 2
        y_new += height / 2
        
        # Reconstruct bounding box from rotated center
        half_w = (x2 - x1) / 2
        half_h = (y2 - y1) / 2
        
        x1_proj = x_new - half_w
        y1_proj = y_new - half_h
        x2_proj = x_new + half_w
        y2_proj = y_new + half_h
        
        # Clamp to image bounds
        x1_proj = max(0, min(int(x1_proj), width))
        y1_proj = max(0, min(int(y1_proj), height))
        x2_proj = max(0, min(int(x2_proj), width))
        y2_proj = max(0, min(int(y2_proj), height))
        
        return (x1_proj, y1_proj, x2_proj, y2_proj)
    
    def _crop_aligned_face(self, rotated_img, projected_bbox):
        """
        Crop the aligned face from rotated image.
        
        Args:
            rotated_img: Rotated sub-image
            projected_bbox: (x1, y1, x2, y2) projected coordinates
        
        Returns:
            Cropped face region
        """
        x1, y1, x2, y2 = projected_bbox
        return rotated_img[y1:y2, x1:x2]

