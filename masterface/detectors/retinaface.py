"""
RetinaFace Detector Module

Direct integration with retinaface library (retina-face package) for face detection.
Uses highest confidence face and requires all 5 landmarks for proper ArcFace alignment.
"""

import os
import numpy as np
import cv2
from typing import Optional, Tuple
from datetime import datetime

# Force CPU mode if GPU/CuDNN issues occur
# Set environment variable before importing RetinaFace
if 'CUDA_VISIBLE_DEVICES' not in os.environ:
    # Try to use CPU if GPU has issues - can be overridden by user
    pass

try:
    from retinaface import RetinaFace
except ImportError:
    raise ImportError(
        "retinaface library not found. Install it with: pip install retina-face"
    )

from masterface.detectors.alignment import align_face_arcface


class RetinaFaceDetector:
    """
    RetinaFace detector using retinaface library directly.
    
    This component accepts RGB input only. BGR conversion is handled internally.
    Always selects the face with most overlap to image center and requires all 5 landmarks.
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize RetinaFace detector.
        
        Args:
            confidence_threshold: Minimum confidence threshold (default: 0.5)
                                 Faces below this threshold will trigger debug image saving
        """
        self.confidence_threshold = confidence_threshold
    
    def detect_face(
        self, 
        img: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Detect face in image and return bounding box, landmarks, and confidence.
        
        This component accepts RGB input only. BGR conversion is handled internally.
        
        Args:
            img: Input image (H, W, C) in RGB format, uint8
        
        Returns:
            Tuple of (bounding_box, landmarks, confidence)
            - bounding_box: [x1, y1, x2, y2] coordinates
            - landmarks: Array of shape (5, 2) with [left_eye, right_eye, nose, left_mouth, right_mouth]
            - confidence: Detection confidence score (0-1)
        
        Raises:
            ValueError: If no face detected or landmarks missing
        """
        # This component accepts RGB input only. Converts to BGR internally for RetinaFace library.
        # Convert to uint8 if needed
        if img.max() <= 1.0:
            img_uint8 = (img * 255).astype(np.uint8)
        else:
            img_uint8 = img.astype(np.uint8)
        
        # Convert RGB to BGR - RetinaFace library expects BGR format
        # (confirmed by preprocess.py lines 141-143 which do BGR→RGB conversion internally)
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)
        
        # RetinaFace.detect_faces returns a dictionary
        # Format: {'face_1': {'facial_area': [x1, y1, x2, y2], 'landmarks': {...}, 'score': ...}, ...}
        # Use threshold=0.5 and allow_upscaling=True for better recall on small images
        try:
            faces = RetinaFace.detect_faces(img_bgr, threshold=0.5, allow_upscaling=True)
        except Exception as e:
            # Handle GPU/CuDNN errors - provide helpful error message
            error_msg = (
                f"RetinaFace detection failed: {str(e)}\n"
                f"Image info: shape={img_uint8.shape}, dtype={img_uint8.dtype}, "
                f"value_range=[{img_uint8.min()}, {img_uint8.max()}]\n"
                f"If this is a GPU/CuDNN error, try setting CUDA_VISIBLE_DEVICES='' to force CPU mode."
            )
            raise RuntimeError(error_msg) from e
        
        if not faces or len(faces) == 0:
            raise ValueError(
                f"No faces detected in image. RetinaFace found 0 faces. "
                f"Image shape: {img_uint8.shape}, dtype: {img_uint8.dtype}, "
                f"value range: [{img_uint8.min()}, {img_uint8.max()}]"
            )
        
        # Create imaginary centered bounding box with width of 5px
        h, w = img_uint8.shape[:2]
        center_x = w / 2.0
        center_y = h / 2.0
        center_box_width = 5.0
        center_box_height = 5.0
        center_box = np.array([
            center_x - center_box_width / 2.0,  # x1
            center_y - center_box_height / 2.0,  # y1
            center_x + center_box_width / 2.0,  # x2
            center_y + center_box_height / 2.0  # y2
        ], dtype=np.float32)
        
        # Select face with most overlap with centered box
        best_face_key = None
        best_overlap = -1.0
        
        for face_key, face_data in faces.items():
            facial_area = face_data.get('facial_area', [])
            if len(facial_area) != 4:
                continue
            
            face_bbox = np.array(facial_area, dtype=np.float32)  # [x1, y1, x2, y2]
            
            # Calculate intersection over union (IoU) with center box
            # Intersection
            x1_inter = max(center_box[0], face_bbox[0])
            y1_inter = max(center_box[1], face_bbox[1])
            x2_inter = min(center_box[2], face_bbox[2])
            y2_inter = min(center_box[3], face_bbox[3])
            
            if x2_inter <= x1_inter or y2_inter <= y1_inter:
                # No intersection
                overlap = 0.0
            else:
                # Calculate intersection area
                inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
                
                # Calculate union area
                center_area = center_box_width * center_box_height
                face_area = (face_bbox[2] - face_bbox[0]) * (face_bbox[3] - face_bbox[1])
                union_area = center_area + face_area - inter_area
                
                # IoU (intersection over union)
                overlap = inter_area / union_area if union_area > 0 else 0.0
            
            if overlap > best_overlap:
                best_overlap = overlap
                best_face_key = face_key
        
        if best_face_key is None:
            raise ValueError("No valid face found in detection results.")
        
        face_data = faces[best_face_key]
        
        # Extract bounding box
        facial_area = face_data.get('facial_area', [])
        if len(facial_area) != 4:
            raise ValueError(f"Invalid bounding box format: expected 4 values, got {len(facial_area)}")
        bbox = np.array(facial_area, dtype=np.float32)  # [x1, y1, x2, y2]
        
        # Extract landmarks - RetinaFace returns landmarks as dict with keys:
        # 'left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right'
        # IMPORTANT: RetinaFace uses person's left/right (anatomical perspective)
        # but InsightFace expects image left/right (viewer's perspective) - these are SWAPPED!
        landmarks_dict = face_data.get('landmarks', {})
        
        if not landmarks_dict:
            raise ValueError("No landmarks found in detection results. All 5 landmarks are required.")
        
        # Extract landmarks in InsightFace order (image left/right, not person's left/right)
        # InsightFace order: [left_eye, right_eye, nose, left_mouth, right_mouth] (viewer's perspective)
        # RetinaFace person's left_eye = InsightFace's right_eye (and vice versa)
        required_keys = ['right_eye', 'left_eye', 'nose', 'mouth_right', 'mouth_left']
        landmarks_list = []
        
        for key in required_keys:
            if key not in landmarks_dict:
                raise ValueError(
                    f"Missing landmark '{key}'. All 5 landmarks are required. "
                    f"Found keys: {list(landmarks_dict.keys())}"
                )
            landmark = landmarks_dict[key]
            # Handle different formats: list, tuple, or numpy array
            if isinstance(landmark, (list, tuple, np.ndarray)):
                if len(landmark) != 2:
                    raise ValueError(f"Invalid landmark '{key}': expected [x, y], got {landmark}")
                landmarks_list.append([float(landmark[0]), float(landmark[1])])
            else:
                raise ValueError(f"Invalid landmark '{key}' format: expected list/tuple/array, got {type(landmark)}")
        
        landmarks = np.array(landmarks_list, dtype=np.float32)
        
        # Validate landmarks shape
        if landmarks.shape != (5, 2):
            raise ValueError(f"Invalid landmarks shape: expected (5, 2), got {landmarks.shape}")
        
        # Get confidence of selected face
        selected_confidence = face_data.get('score', 0.0)
        
        return bbox, landmarks, selected_confidence
    
    def extract_and_align_face(
        self,
        img: np.ndarray,
        debug_folder: Optional[str] = None,
        image_idx: Optional[int] = None
    ) -> np.ndarray:
        """
        Detect face and align it using ArcFace alignment.
        
        This component accepts RGB input only. BGR conversion is handled internally.
        
        Args:
            img: Input image (H, W, C) in RGB format, uint8
            debug_folder: Optional folder path to save low-confidence detections
            image_idx: Optional image index for debug filename
        
        Returns:
            Aligned face image (112, 112, C) in RGB format, uint8
        
        Raises:
            ValueError: If face not detected or landmarks missing
            RuntimeError: If alignment fails
        """
        # Detect face
        bbox, landmarks, confidence = self.detect_face(img)
        
        # Check confidence threshold and save debug image if needed
        if confidence < self.confidence_threshold:
            if debug_folder is not None:
                self._save_debug_image(img, bbox, landmarks, confidence, debug_folder, image_idx)
        
        # Align face using ArcFace alignment on the FULL image
        # InsightFace aligns the full image, not a crop - the transformation automatically
        # crops and scales to 112x112 output
        # Landmarks are in original image coordinates
        try:
            aligned_face = align_face_arcface(img, landmarks)
        except Exception as e:
            raise RuntimeError(f"ArcFace alignment failed: {str(e)}")
        
        return aligned_face
    
    def _save_debug_image(
        self,
        img: np.ndarray,
        bbox: np.ndarray,
        landmarks: np.ndarray,
        confidence: float,
        debug_folder: str,
        image_idx: Optional[int] = None
    ):
        """
        Save debug image with bounding box for low-confidence detections.
        
        Args:
            img: Original image
            bbox: Bounding box [x1, y1, x2, y2]
            landmarks: Landmarks array (5, 2)
            confidence: Detection confidence
            debug_folder: Folder to save debug image
            image_idx: Optional image index
        """
        try:
            os.makedirs(debug_folder, exist_ok=True)
            
            # Create copy of image for drawing
            debug_img = img.copy()
            
            # Draw bounding box
            x1, y1, x2, y2 = bbox.astype(int)
            cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw landmarks
            for i, (x, y) in enumerate(landmarks):
                cv2.circle(debug_img, (int(x), int(y)), 3, (255, 0, 0), -1)
            
            # Add confidence text
            cv2.putText(
                debug_img,
                f"Conf: {confidence:.3f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
            
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            if image_idx is not None:
                filename = f"low_confidence_face_{image_idx}_{timestamp}.jpg"
            else:
                filename = f"low_confidence_face_{timestamp}.jpg"
            
            filepath = os.path.join(debug_folder, filename)
            
            # Save image (convert RGB to BGR for cv2.imwrite)
            debug_img_bgr = cv2.cvtColor(debug_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filepath, debug_img_bgr)
            
        except Exception as e:
            # Don't fail if debug image saving fails
            print(f"Warning: Failed to save debug image: {e}")

