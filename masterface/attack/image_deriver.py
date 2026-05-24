"""
Image derivation for face generation.
"""

from copy import deepcopy
# Add PyTorch imports
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np 

class AbstractImageDeriver:
    """Abstract base class for image derivation."""
    
    def __init__(self, face_mapper, source_face, deriveImg_iterations, 
                 clip_to_min, clip_to_max, deriveImg_perturbation_limit, 
                 img_size, result_logger):
        """
        Initialize the abstract image deriver.
        
        Args:
            face_mapper: Face descriptor model
            source_face: Base face to derive images from
            deriveImg_iterations: Number of iterations
            clip_to_min: Minimum value to clip to
            clip_to_max: Maximum value to clip to
            deriveImg_perturbation_limit: Maximum perturbation allowed
            img_size: Image size
            result_logger: ResultLogger object
        """
        self.face_mapper = face_mapper
        self.source_face = source_face
        self.deriveImg_iterations = deriveImg_iterations
        self.clip_to_min = clip_to_min
        self.clip_to_max = clip_to_max
        self.deriveImg_perturbation_limit = deriveImg_perturbation_limit
        self.img_size = img_size
        self.result_logger = result_logger
    
    def deriveImg(self, destination_embedding):
        """
        Derive an image to match a target embedding.
        
        Args:
            destination_embedding: Target embedding
            
        Returns:
            Derived image
        """
        raise NotImplementedError("Subclasses must implement deriveImg method")

# ---- PyTorch Image Deriver ----
class PyTorchImageDeriver(AbstractImageDeriver):
    """Implementation of image derivation using PyTorch."""
    
    def __init__(self, face_mapper, source_face,
                 deriveImg_loss_function, deriveImg_iterations, clip_to_min,
                 clip_to_max, deriveImg_perturbation_limit, img_size,
                 result_logger, device):
        """
        Initialize the PyTorch image deriver.

        Args:
            face_mapper: PyTorch Face descriptor model (already on target device)
            source_face: Base face (NumPy array) to derive images from
            deriveImg_loss_function: Loss function compatible with PyTorch tensors
            deriveImg_iterations: Number of iterations
            clip_to_min: Minimum value to clip to
            clip_to_max: Maximum value to clip to
            deriveImg_perturbation_limit: Maximum perturbation allowed
            img_size: Image size
            result_logger: ResultLogger object
            device: PyTorch device ('cuda' or 'cpu')
        """
        super().__init__(
            face_mapper, source_face, deriveImg_iterations,
            clip_to_min, clip_to_max, deriveImg_perturbation_limit,
            img_size, result_logger
        )
        self.deriveImg_loss_function = deriveImg_loss_function
        self.device = device

        # Ensure the model is in evaluation mode
        self.face_mapper.eval()

    def deriveImg(self, destination_embedding):
        """
        Derive an image to match a target embedding using PyTorch.
        
        Args:
            destination_embedding: Target embedding (likely NumPy array)
            
        Returns:
            Derived image (PyTorch Tensor on the original device)
        """
        # Ensure destination embedding is a tensor on the correct device
        if isinstance(destination_embedding, np.ndarray):
            dest_embedding_tensor = torch.tensor(destination_embedding, dtype=torch.float32).to(self.device)
        else: # Assume it's already a tensor
            dest_embedding_tensor = destination_embedding.to(self.device)
        dest_embedding_tensor = dest_embedding_tensor.squeeze() # Ensure correct shape for loss calculation

        # Convert source face (NumPy) to tensor, move to device, requires grad
        # Input source_face likely has shape (H, W, C) or (1, H, W, C)
        # Model expects (B, C, H, W)
        source_face_np = self.source_face.reshape(1, self.img_size, self.img_size, 3)
        xadv_tensor = torch.tensor(np.ascontiguousarray(source_face_np), dtype=torch.float32).permute(0, 3, 1, 2).to(self.device)
        xadv_tensor.requires_grad_(True)

        # Keep the original source tensor for perturbation calculation
        source_face_tensor = xadv_tensor.detach().clone()

        # Use Adam optimizer with cosine annealing learning rate schedule
        optimizer = torch.optim.Adam([xadv_tensor], lr=0.1)  # Start higher
        scheduler = CosineAnnealingLR(optimizer, T_max=self.deriveImg_iterations)

        print(f"Starting PyTorch image derivation for {self.deriveImg_iterations} iterations...")
        for i in range(self.deriveImg_iterations):
            optimizer.zero_grad()

            # Get model prediction
            prediction = self.face_mapper(xadv_tensor)
            prediction = prediction.squeeze() # Ensure correct shape for loss
            
            # Calculate loss
            loss = self.deriveImg_loss_function(prediction, dest_embedding_tensor)
            loss_val = loss.item()
            
            if i % 10 == 0:
                 self.result_logger.loss_log(iter=i,
                                              loss=loss_val,
                                              file_name='phase2_loss.csv')
            if i % 100 == 0:
                 current_lr = optimizer.param_groups[0]['lr']
                 print(f'PyTorch Phase 2: iteration: {i} of {self.deriveImg_iterations} loss: {loss_val:.4f}, lr: {current_lr:.6f}')

            # Backpropagate
            loss.backward()
            optimizer.step()
            scheduler.step()  # Update learning rate

            # Apply perturbation limit (L-infinity norm)
            if self.deriveImg_perturbation_limit is not None:
                with torch.no_grad(): # Ensure operations inside are not tracked
                    perturbation = xadv_tensor - source_face_tensor
                    perturbation = torch.clamp(perturbation, 
                                               -self.deriveImg_perturbation_limit, 
                                                self.deriveImg_perturbation_limit)
                    xadv_tensor.data = source_face_tensor + perturbation # Update tensor data directly

            # Clip values to valid range (e.g., [-1, 1] or [0, 1] depending on normalization)
            with torch.no_grad():
                 xadv_tensor.data = torch.clamp(xadv_tensor.data, self.clip_to_min, self.clip_to_max)

        print("PyTorch image derivation finished.")
        # Detach the tensor from the computation graph before returning
        return xadv_tensor.detach()


class TensorflowImageDeriver(AbstractImageDeriver):
    """Implementation of image derivation using TensorFlow."""
    
    def __init__(self, face_mapper, source_face, 
                deriveImg_loss_function, deriveImg_iterations, clip_to_min, 
                clip_to_max, deriveImg_perturbation_limit, img_size,
                result_logger):
        """
        Initialize the TensorFlow image deriver.
        
        Args:
            face_mapper: Face descriptor model
            source_face: Base face to derive images from
            deriveImg_loss_function: Loss function for derivation
            deriveImg_iterations: Number of iterations
            clip_to_min: Minimum value to clip to
            clip_to_max: Maximum value to clip to
            deriveImg_perturbation_limit: Maximum perturbation allowed
            img_size: Image size
            result_logger: ResultLogger object
        """
        # Import TensorFlow here to avoid early initialization conflicts
        import tensorflow as tf
        self.tf = tf
        
        super().__init__(
            face_mapper, source_face, deriveImg_iterations, 
            clip_to_min, clip_to_max, deriveImg_perturbation_limit, 
            img_size, result_logger
        )
        self.deriveImg_loss_function = deriveImg_loss_function
    
    def deriveImg(self, destination_embedding):
        """
        Derive an image to match a target embedding using TensorFlow.
        
        Args:
            destination_embedding: Target embedding
            
        Returns:
            Derived image
        """
        from tensorflow.keras.optimizers import Adam
        tf = self.tf
        
        optimizer = Adam()
        xadv = deepcopy(self.source_face)
        xadv = xadv.reshape(1, self.img_size, self.img_size, 3)
        xadv = tf.Variable(xadv, trainable=True)

        for i in range(self.deriveImg_iterations):
            with tf.GradientTape() as tape:
                tape.watch(xadv)
                prediction = self.face_mapper(xadv)
                loss = self.deriveImg_loss_function(prediction, destination_embedding)
                
                if i % 10 == 0:
                    self.result_logger.loss_log(iter=i,
                                 loss=tf.math.reduce_sum(loss).numpy(),
                                 file_name='phase2_loss.csv')
                if i%100 == 0:
                    print(f'Phase 2: iteration: {i} of {self.deriveImg_iterations} loss: {tf.math.reduce_sum(loss).numpy():.4f}')

            # Get the gradients of the loss w.r.t to the input image
            gradient = tape.gradient(loss, xadv)
            optimizer.apply_gradients(zip([gradient], [xadv]))

            # Apply perturbation limit if specified
            if self.deriveImg_perturbation_limit is not None:
                perturbation = self.source_face - xadv.numpy()
                perturbation = tf.clip_by_value(
                    perturbation, 
                    -self.deriveImg_perturbation_limit, 
                    self.deriveImg_perturbation_limit
                )
                xadv.assign(self.source_face - perturbation)

            # Clip values to image valid value range
            xadv.assign(tf.clip_by_value(xadv, self.clip_to_min, self.clip_to_max))

        return xadv