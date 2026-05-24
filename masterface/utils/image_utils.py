"""
Utility functions for image processing in the DodgePersonationAttack system.
"""
import numpy as np
from PIL import Image
from mtcnn.mtcnn import MTCNN

# Initialize MTCNN face detector
_mtcnn = MTCNN()

class ImageUtils:
    """Utility functions for image processing."""
    
    @staticmethod
    def l2norm(vec):
        """Normalize a vector to unit length using L2 norm."""
        return vec / np.sqrt(np.sum(vec ** 2, -1, keepdims=True))

    @staticmethod
    def img_resize_pil(img, output_dim):
        """
        Resize image using PIL.
        
        The resize method uses BOX resampling to make iterative use of MTCNN possible.
        Using LANCZOS instead would cause coverage to drop (first observed defense).
        
        Args:
            img: Input image as numpy array
            output_dim: Target dimensions (square)
            
        Returns:
            Resized image as numpy array
        """
        image = Image.fromarray(img)
        image = image.resize(size=(output_dim, output_dim), resample=Image.BOX)
        image = np.asarray(image, 'float64')
        return image

    @staticmethod
    def clip_to_0_255_and_change_dtype_to_uint8(img):
        """Clip image values to [0, 255] range and convert to uint8."""
        return np.clip(img, a_min=0, a_max=255).astype(np.uint8)

    @staticmethod
    def face_detection(img_):
        """
        Extract face from an image using MTCNN.
        
        Note: This is a legacy method for basic MTCNN detection.
        For advanced MTCNN variants (e.g., mtcnn_davidsandberg), use 
        detect_and_extract_face() instead.
        """
        output = _mtcnn.detect_faces(img_)
        (x, y, width, height) = output[0]['box']
        
        # Fix a bug in MTCNN: https://github.com/ipazc/mtcnn/issues/11
        if x < 0: x = 0
        if y < 0: y = 0
        
        extracted_face = img_[y:y + height, x:x + width, :]
        return extracted_face

    @staticmethod
    def detect_and_extract_face(img, img_size, detector='mtcnn', margin=100):
        """
        Detect and extract face from image using specified detector (single-pass).
        
        This is the recommended method for Phase 2 face detection. It replaces
        the iterative make_image_fit_to_mtcnn() with a single-pass approach.
        
        Args:
            img: Input image as numpy array (H, W, C) in RGB format, uint8
            img_size: Target size for the output face (square)
            detector: Detector to use ('mtcnn', 'mtcnn_davidsandberg', 'mtcnn_serengil', 'retinaface', 'dlib')
            margin: Margin (in pixels) to add around image before RetinaFace detection.
                    Only used when detector='retinaface'. Set to 0 to disable. Default: 100.
            
        Returns:
            Extracted and resized face as numpy array (img_size, img_size, 3), uint8
            
        Raises:
            ValueError: If face detection fails
            ImportError: If required detector library is not installed
        """
        # Ensure uint8 format
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        detector = detector.lower()
        
        if detector == 'mtcnn':
            # Single-pass MTCNN detection
            try:
                extracted_face = ImageUtils.face_detection(img)
            except Exception as e:
                raise ValueError(f"MTCNN face detection failed: {e}")
            
            # Resize to target size using BOX resampling
            resized_face = ImageUtils.img_resize_pil(extracted_face, img_size)
            resized_face = np.asarray(resized_face, 'uint8')
            
            return resized_face
        
        elif detector == 'mtcnn_davidsandberg':
            # MTCNN with David Sandberg's FaceNet alignment strategy
            # Uses center-weighted face selection and margin-based cropping
            try:
                from masterface.detectors.mtcnn_ds import MTCNNDavidsandbergDetector
            except ImportError as e:
                raise ImportError(f"MTCNN Davidsandberg detector not available: {e}")
            
            try:
                # Initialize detector with Sandberg's parameters
                # margin=44 is the default for 182x182 output (scales proportionally)
                detector_instance = MTCNNDavidsandbergDetector(margin=44)
                
                # Detect face and get margin-adjusted bounding box
                bbox = detector_instance.detect_face(img)
                
                # Crop with margin-adjusted bbox
                cropped = img[bbox[1]:bbox[3], bbox[0]:bbox[2], :]
                
                # Resize using bilinear interpolation (Sandberg's approach)
                resized = Image.fromarray(cropped).resize(
                    (img_size, img_size), 
                    resample=Image.BILINEAR
                )
                
                return np.array(resized, dtype=np.uint8)
                
            except Exception as e:
                raise ValueError(f"MTCNN Davidsandberg detection failed: {e}")
        
        elif detector == 'mtcnn_serengil':
            # MTCNN with DeepFace/Serengil alignment (eye-based rotation)
            # Uses proportional margins, eye-based rotation, and coordinate projection
            try:
                from masterface.detectors.mtcnn_serengil import MTCNNSerengilDetector
            except ImportError as e:
                raise ImportError(f"MTCNN Serengil detector not available: {e}")
            
            try:
                # Initialize detector with 50% proportional margins
                detector_instance = MTCNNSerengilDetector(margin_percent=0.5)
                
                # Detect and align face with eye-based rotation
                detected_face = detector_instance.detect_and_align_face(img, target_size=img_size)
                
                return detected_face
                
            except Exception as e:
                raise ValueError(f"MTCNN Serengil detection/alignment failed: {e}")
            
        elif detector == 'retinaface':
            # RetinaFace with optional margin to handle faces that fill the image
            try:
                from masterface.detectors.cfp_preprocessing import resize_with_padding
                from masterface.detectors.retinaface import RetinaFaceDetector
                from masterface.detectors.alignment import align_face_arcface
            except ImportError as e:
                raise ImportError(f"RetinaFace dependencies not available: {e}")
            
            try:
                detector_instance = RetinaFaceDetector()
                
                if margin > 0:
                    # Add margin to prevent RetinaFace failure when face fills image
                    img_padded, scale, x_offset, y_offset = resize_with_padding(
                        img, target_size=250, margin=margin
                    )
                    
                    # Detect on padded image
                    bbox, landmarks, conf = detector_instance.detect_face(img_padded)
                    
                    # Transform landmarks back to original image coordinates
                    landmarks = (landmarks - np.array([x_offset, y_offset])) / scale
                else:
                    # No margin - detect directly on original image
                    bbox, landmarks, conf = detector_instance.detect_face(img)
                
                # Align face on original image using ArcFace alignment
                aligned_face = align_face_arcface(img, landmarks)
                
                # Resize to target size if different from 112x112 (ArcFace default)
                if img_size != 112:
                    aligned_face = ImageUtils.img_resize_pil(aligned_face, img_size)
                    aligned_face = np.asarray(aligned_face, 'uint8')
                
                return aligned_face
                
            except Exception as e:
                raise ValueError(f"RetinaFace detection/alignment failed: {e}")
        
        elif detector == 'dlib':
            # Use DeepFace's dlib integration
            try:
                import cv2
                from deepface.modules import detection
            except ImportError as e:
                raise ImportError(f"Dlib/DeepFace dependencies not available: {e}")
            
            try:
                # Convert RGB to BGR for DeepFace
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                
                # Apply detector
                face_objs = detection.extract_faces(
                    img_path=img_bgr,
                    detector_backend='dlib',
                    enforce_detection=True,
                    align=True,
                    normalize_face=False
                )
                
                if not face_objs or len(face_objs) == 0:
                    raise ValueError("Dlib: No face detected")
                
                face = face_objs[0]['face']
                
                # Convert to uint8 if needed
                if face.max() <= 1.0:
                    face = (face * 255).astype(np.uint8)
                else:
                    face = face.astype(np.uint8)
                
                # Resize to target size if needed
                if face.shape[0] != img_size or face.shape[1] != img_size:
                    face = cv2.resize(face, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                
                return face
                
            except Exception as e:
                raise ValueError(f"Dlib face detection failed: {e}")
        
        else:
            raise ValueError(f"Unknown detector: '{detector}'. Supported: 'mtcnn', 'mtcnn_davidsandberg', 'mtcnn_serengil', 'retinaface', 'dlib'") 