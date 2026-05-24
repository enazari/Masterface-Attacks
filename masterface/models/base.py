from abc import ABC, abstractmethod

class BaseFaceMapper(ABC):
    """
    Base class for all face descriptor models.
    All face descriptor implementations should inherit from this class.
    """
    
    @classmethod
    def force_cpu_only(cls):
        """Return True if this model should only run on CPU, False otherwise."""
        return False
    
    @classmethod
    @abstractmethod
    def get_name(cls):
        """Return the identifier name of the face descriptor model."""
        pass
    
    @classmethod
    @abstractmethod
    def get_input_size(cls):
        """Return the required input size for the model."""
        pass
    
    @classmethod
    @abstractmethod
    def get_model(cls, device='cpu'):
        """Return the face descriptor model."""
        pass
    
    @classmethod
    @abstractmethod
    def perform_preprocessing(cls, imgs):
        """
        Preprocess images for model input.
        Args:
            imgs: Raw images, typically in range [0, 255]
        Returns:
            Normalized images suitable for model input
        """
        pass
    
    @classmethod
    @abstractmethod
    def undo_preprocessing(cls, imgs):
        """
        Convert normalized images back to original format.
        Args:
            imgs: Normalized images from model or preprocessing
        Returns:
            Images in their original format/range
        """
        pass
    
    @classmethod
    def get_model_with_preprocessors(cls):
        """
        Return the model along with preprocessing and unpreprocessing functions.
        Returns:
            tuple: (model, undo_preprocessing_function, preprocessing_function, input_size)
        """
        return cls.get_model(), cls.undo_preprocessing, cls.perform_preprocessing, cls.get_input_size() 
    
    @classmethod
    @abstractmethod
    def get_model_output_range(cls):
        """Return the valid output range for the model."""
        pass