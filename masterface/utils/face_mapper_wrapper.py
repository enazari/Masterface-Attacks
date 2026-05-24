"""
Wrapper for face descriptor models.
"""
import numpy as np
import torch
from masterface.utils.image_utils import ImageUtils

class FaceMapperWrapper:
    """Wrapper for the face descriptor model with L2 normalization."""
    
    def __init__(self, face_mapper, device=None):
        """
        Initialize the face descriptor wrapper.
        
        Args:
            face_mapper: Base face descriptor model
            device: Optional device hint (e.g., torch.device). Not strictly used here
                    as model placement is handled by DataManager, but added for signature consistency.
        """
        self.model = face_mapper
        self.device = device # Store the device if provided
        # Get model name from the model's name attribute or class name
        self.model_name = getattr(face_mapper, 'name', face_mapper.__class__.__name__)
    
    def return_embeddings(self, data, img_normalizer_function):
        """
        Convert preprocessed images to face embeddings.
        
        Args:
            data: Numpy array of preprocessed images
            img_normalizer_function: Function to normalize images
            
        Returns:
            Numpy array of face embeddings
        """
        embeddings = []
        if data.shape[0] == 0: 
            return np.array(embeddings)

        data = data.reshape(-1, data.shape[-3], data.shape[-2], data.shape[-1])
        
        # Check if model is PyTorch
        is_pytorch = isinstance(self.model, torch.nn.Module)
        
        for index, img in enumerate(data):
            img = img.reshape((1,) + img.shape)
            preprocessed = img_normalizer_function(img)
            
            # Convert to tensor if PyTorch model
            if is_pytorch:
                # Convert numpy (B, H, W, C) to tensor (B, C, H, W)
                preprocessed_tensor = torch.from_numpy(preprocessed).permute(0, 3, 1, 2).float()
                if self.device is not None:
                    preprocessed_tensor = preprocessed_tensor.to(self.device)
                
                with torch.no_grad():
                    embedding = self.model(preprocessed_tensor)
                    embedding = embedding.cpu().numpy()
            else:
                # TensorFlow/Keras model
                embedding = self.model(preprocessed)
                if hasattr(embedding, 'numpy'):
                    embedding = embedding.numpy()
            
            embeddings.append(embedding)

        embeddings_np = np.array(embeddings)
        embeddings_np = embeddings_np.reshape(-1, 1, embeddings_np.shape[-1])
        return embeddings_np
    
    def preprocess_face_with_detection(self, face_img, img_size, img_normalizer_function, detector='mtcnn'):
        """
        Preprocess a face image using specified detector (single-pass detection).
        
        This is the recommended method for preprocessing faces in Phase 2.
        It uses a single-pass detection approach instead of iterative MTCNN.
        
        Args:
            face_img: Face image as numpy array (H, W, C)
            img_size: Target image size (square)
            img_normalizer_function: Image normalization function
            detector: Detector to use ('mtcnn', 'retinaface', 'dlib')
            
        Returns:
            Preprocessed face image (1, img_size, img_size, 3)
            
        Raises:
            ValueError: If face detection fails
        """
        # Ensure 3 channels
        if face_img.ndim == 3 and face_img.shape[2] > 3:
            face_img = face_img[:, :, :3]
        
        # Convert [0,1] to [0,255] if needed
        if np.max(face_img) < 2:
            face_img = face_img * 255
            face_img = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(face_img)
        
        # Single-pass face detection using specified detector
        try:
            detected_face = ImageUtils.detect_and_extract_face(face_img, img_size, detector=detector)
        except Exception as e:
            raise ValueError(f'Face detection with {detector} was unsuccessful: {e}')
        
        # Normalize the detected face
        normalized_face = img_normalizer_function(detected_face)
        
        return normalized_face.reshape(1, img_size, img_size, 3) 