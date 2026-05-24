"""
MTCNN Davidsandberg Detector Module

Replicates David Sandberg's face alignment strategy from the original FaceNet repository.
Uses center-weighted face selection and margin-based cropping.

Reference: https://github.com/davidsandberg/facenet/blob/master/src/align/align_dataset_mtcnn.py
MIT License - Copyright (c) 2016 David Sandberg
"""

import numpy as np
from typing import Tuple
from mtcnn.mtcnn import MTCNN


class MTCNNDavidsandbergDetector:
    """
    MTCNN detector using David Sandberg's FaceNet alignment strategy.
    
    Key differences from standard MTCNN:
    - Center-weighted face selection: Prefers larger faces closer to image center
    - Margin-based cropping: Adds configurable margin around detected bounding box
    - Specific MTCNN parameters matching Sandberg's implementation
    
    Parameters from Sandberg's align_dataset_mtcnn.py:
    - minsize: 20 (minimum face size to detect)
    - threshold: [0.6, 0.7, 0.7] (three-stage detection thresholds)
    - factor: 0.709 (scale factor for image pyramid)
    - margin: 44 (margin around bounding box in pixels, default for 182x182 output)
    """
    
    def __init__(self, minsize: int = 20, threshold: list = None, 
                 factor: float = 0.709, margin: int = 44):
        """
        Initialize MTCNN Davidsandberg detector.
        
        Args:
            minsize: Minimum face size to detect (default: 20)
            threshold: Three-stage detection thresholds (default: [0.6, 0.7, 0.7])
            factor: Scale factor for image pyramid (default: 0.709)
            margin: Margin around bounding box in pixels (default: 44)
        """
        self.minsize = minsize
        self.threshold = threshold if threshold is not None else [0.6, 0.7, 0.7]
        self.factor = factor
        self.margin = margin
        
        # Initialize MTCNN detector
        # Note: The mtcnn.mtcnn.MTCNN library doesn't directly expose these parameters
        # in the same way as align.detect_face, but we use the library's defaults
        self.detector = MTCNN()
    
    def detect_face(self, img: np.ndarray) -> np.ndarray:
        """
        Detect face in image and return margin-adjusted bounding box.
        
        Uses David Sandberg's center-weighted face selection when multiple faces
        are detected: prefers larger faces that are closer to the image center.
        
        Args:
            img: Input image (H, W, C) in RGB format, uint8
        
        Returns:
            Bounding box as [x1, y1, x2, y2] with margin applied
            
        Raises:
            ValueError: If no face detected or detection fails
        """
        # Ensure uint8 format
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Detect faces using MTCNN
        detections = self.detector.detect_faces(img_uint8)
        
        if not detections or len(detections) == 0:
            raise ValueError("No face detected by MTCNN Davidsandberg detector")
        
        # Get image size
        img_size = np.asarray(img_uint8.shape)[0:2]  # [height, width]
        
        # Select best face using Sandberg's algorithm
        bbox = self._select_best_face(detections, img_size)
        
        # Apply margin to bounding box (Sandberg's approach)
        bbox_with_margin = self._apply_margin(bbox, img_size)
        
        return bbox_with_margin
    
    def _select_best_face(self, detections: list, img_size: np.ndarray) -> np.ndarray:
        """
        Select best face using David Sandberg's center-weighted algorithm.
        
        Formula: argmax(bounding_box_size - offset_dist_squared * 2.0)
        This prefers larger faces while giving extra weight to faces near the center.
        
        Args:
            detections: List of detection dictionaries from MTCNN
            img_size: Image size as [height, width]
        
        Returns:
            Selected bounding box as [x1, y1, x2, y2]
        """
        if len(detections) == 1:
            # Only one face, return it directly
            box = detections[0]['box']
            # Convert from [x, y, width, height] to [x1, y1, x2, y2]
            return np.array([box[0], box[1], box[0] + box[2], box[1] + box[3]])
        
        # Multiple faces detected - use Sandberg's selection algorithm
        bboxes = []
        for det in detections:
            box = det['box']
            # Convert to [x1, y1, x2, y2] format
            bboxes.append([box[0], box[1], box[0] + box[2], box[1] + box[3]])
        
        det = np.array(bboxes)
        
        # Calculate bounding box sizes
        bounding_box_size = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        
        # Calculate image center
        img_center = img_size / 2  # [center_height, center_width]
        
        # Calculate offsets from center
        # Note: img_center[1] is width, img_center[0] is height
        offsets = np.vstack([
            (det[:, 0] + det[:, 2]) / 2 - img_center[1],  # x offset from center
            (det[:, 1] + det[:, 3]) / 2 - img_center[0]   # y offset from center
        ])
        
        # Calculate squared distance from center
        offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
        
        # Select face with maximum: size - 2 * distance^2
        # This gives extra weight to centering
        index = np.argmax(bounding_box_size - offset_dist_squared * 2.0)
        
        return det[index, :]
    
    def _apply_margin(self, bbox: np.ndarray, img_size: np.ndarray) -> np.ndarray:
        """
        Apply margin around bounding box, clipping to image boundaries.
        
        Args:
            bbox: Bounding box as [x1, y1, x2, y2]
            img_size: Image size as [height, width]
        
        Returns:
            Margin-adjusted bounding box as [x1, y1, x2, y2], clipped to image bounds
        """
        margin_half = self.margin / 2
        
        # Apply margin
        bb = np.zeros(4, dtype=np.int32)
        bb[0] = np.maximum(bbox[0] - margin_half, 0)  # x1
        bb[1] = np.maximum(bbox[1] - margin_half, 0)  # y1
        bb[2] = np.minimum(bbox[2] + margin_half, img_size[1])  # x2 (width)
        bb[3] = np.minimum(bbox[3] + margin_half, img_size[0])  # y2 (height)
        
        return bb
    
    def get_landmarks(self, img: np.ndarray) -> np.ndarray:
        """
        Get facial landmarks for detected face.
        
        Args:
            img: Input image (H, W, C) in RGB format, uint8
        
        Returns:
            Landmarks as array of shape (5, 2) with [x, y] coordinates
            Order: [left_eye, right_eye, nose, mouth_left, mouth_right]
            
        Raises:
            ValueError: If no face detected
        """
        # Ensure uint8 format
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Detect faces
        detections = self.detector.detect_faces(img_uint8)
        
        if not detections or len(detections) == 0:
            raise ValueError("No face detected")
        
        # Get image size for face selection
        img_size = np.asarray(img_uint8.shape)[0:2]
        
        # Select best face (same as detect_face)
        if len(detections) == 1:
            selected_detection = detections[0]
        else:
            # Need to find which detection corresponds to our selected bbox
            # For simplicity, use the same selection logic
            bboxes = []
            for det in detections:
                box = det['box']
                bboxes.append([box[0], box[1], box[0] + box[2], box[1] + box[3]])
            
            det_array = np.array(bboxes)
            bounding_box_size = (det_array[:, 2] - det_array[:, 0]) * (det_array[:, 3] - det_array[:, 1])
            img_center = img_size / 2
            offsets = np.vstack([
                (det_array[:, 0] + det_array[:, 2]) / 2 - img_center[1],
                (det_array[:, 1] + det_array[:, 3]) / 2 - img_center[0]
            ])
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
            index = np.argmax(bounding_box_size - offset_dist_squared * 2.0)
            
            selected_detection = detections[index]
        
        # Extract landmarks
        keypoints = selected_detection['keypoints']
        landmarks = np.array([
            keypoints['left_eye'],
            keypoints['right_eye'],
            keypoints['nose'],
            keypoints['mouth_left'],
            keypoints['mouth_right']
        ], dtype=np.float32)
        
        return landmarks


