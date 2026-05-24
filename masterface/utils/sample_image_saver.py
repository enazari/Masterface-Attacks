"""
Sample Image Saver - Utility for saving random sample images for sanity checking.

This module provides functionality to save a small number of random sample images
from datasets to verify face detection, alignment, and cropping quality.
"""

import os
import numpy as np
from PIL import Image
from typing import Optional


class SampleImageSaver:
    """Utility class for saving random sample images for sanity checking."""
    
    @staticmethod
    def save_random_samples(
        images: np.ndarray,
        dataset_name: str,
        output_dir: str,
        num_samples: int = 5,
        seed: int = 42
    ) -> None:
        """
        Save random sample images for sanity checking.
        
        Saves a specified number of random images from a dataset to verify that
        face detection, alignment, and cropping were performed correctly.
        
        Args:
            images: NumPy array of images (N, H, W, C) in RGB format, uint8
            dataset_name: Name of dataset (e.g., "matchset_ms1m_val", "unseen_matchset_cfp")
            output_dir: Directory to save images (results directory)
            num_samples: Number of samples to save (default: 5)
            seed: Random seed for reproducibility (default: 42)
        """
        if len(images) == 0:
            print(f"  ⚠ No images to save for {dataset_name}")
            return
        
        # Determine actual number of samples (might be less than requested)
        actual_num_samples = min(num_samples, len(images))
        
        # Create output subdirectory
        samples_dir = os.path.join(output_dir, "sanity_check_samples")
        os.makedirs(samples_dir, exist_ok=True)
        
        # Set random seed for reproducibility
        rng = np.random.RandomState(seed)
        
        # Select random indices
        if actual_num_samples < len(images):
            selected_indices = rng.choice(len(images), size=actual_num_samples, replace=False)
            selected_indices = sorted(selected_indices)  # Sort for consistent ordering
        else:
            # If we have fewer images than requested, take all
            selected_indices = list(range(len(images)))
        
        # Save each selected image
        saved_count = 0
        for i, idx in enumerate(selected_indices):
            img = images[idx]
            
            # Validate image format
            if img.dtype != np.uint8:
                # Convert to uint8 if needed
                if img.max() <= 1.0:
                    # Normalized to [0, 1]
                    img = (img * 255).astype(np.uint8)
                else:
                    # Assume already in [0, 255] range
                    img = img.astype(np.uint8)
            
            # Ensure RGB format (H, W, C)
            if len(img.shape) == 2:
                # Grayscale - convert to RGB
                img = np.stack([img, img, img], axis=-1)
            elif len(img.shape) == 3 and img.shape[2] == 1:
                # Single channel - convert to RGB
                img = np.concatenate([img, img, img], axis=-1)
            
            # Create filename with dataset name and original index
            filename = f"{dataset_name}_sample_{i}_idx{idx}.jpg"
            filepath = os.path.join(samples_dir, filename)
            
            # Save image
            try:
                pil_img = Image.fromarray(img)
                pil_img.save(filepath, quality=95)
                saved_count += 1
            except Exception as e:
                print(f"  ⚠ Failed to save {filename}: {e}")
        
        print(f"  ✓ Saved {saved_count} sample images for {dataset_name} to {samples_dir}")
    
    @staticmethod
    def save_samples_with_indices(
        images: np.ndarray,
        indices: np.ndarray,
        dataset_name: str,
        output_dir: str,
        num_samples: int = 5,
        seed: int = 42
    ) -> None:
        """
        Save random sample images along with their dataset indices.
        
        Similar to save_random_samples but also saves the original dataset indices
        for reference.
        
        Args:
            images: NumPy array of images (N, H, W, C)
            indices: Array of original dataset indices corresponding to images
            dataset_name: Name of dataset
            output_dir: Directory to save images
            num_samples: Number of samples to save (default: 5)
            seed: Random seed for reproducibility (default: 42)
        """
        if len(images) == 0:
            print(f"  ⚠ No images to save for {dataset_name}")
            return
        
        # Determine actual number of samples
        actual_num_samples = min(num_samples, len(images))
        
        # Create output subdirectory
        samples_dir = os.path.join(output_dir, "sanity_check_samples")
        os.makedirs(samples_dir, exist_ok=True)
        
        # Set random seed
        rng = np.random.RandomState(seed)
        
        # Select random positions
        if actual_num_samples < len(images):
            selected_positions = rng.choice(len(images), size=actual_num_samples, replace=False)
            selected_positions = sorted(selected_positions)
        else:
            selected_positions = list(range(len(images)))
        
        # Save images with their original indices
        saved_count = 0
        for i, pos in enumerate(selected_positions):
            img = images[pos]
            original_idx = indices[pos]
            
            # Validate and convert image format
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            
            # Ensure RGB
            if len(img.shape) == 2:
                img = np.stack([img, img, img], axis=-1)
            elif len(img.shape) == 3 and img.shape[2] == 1:
                img = np.concatenate([img, img, img], axis=-1)
            
            # Filename with original dataset index
            filename = f"{dataset_name}_sample_{i}_origidx{original_idx}.jpg"
            filepath = os.path.join(samples_dir, filename)
            
            try:
                pil_img = Image.fromarray(img)
                pil_img.save(filepath, quality=95)
                saved_count += 1
            except Exception as e:
                print(f"  ⚠ Failed to save {filename}: {e}")
        
        print(f"  ✓ Saved {saved_count} sample images for {dataset_name} to {samples_dir}")
    
    @staticmethod
    def save_samples_with_labels(
        images: np.ndarray,
        lmdb_indices: np.ndarray,
        labels: np.ndarray,
        dataset_name: str,
        output_dir: str,
        num_samples: int = 5,
        seed: int = 42
    ) -> None:
        """
        Save random sample images with their LMDB indices and identity labels.
        
        This is the preferred method for MS1M samples as it includes both the original
        LMDB index and the identity label for verification purposes.
        
        Args:
            images: NumPy array of images (N, H, W, C)
            lmdb_indices: Array of original LMDB indices
            labels: Array of identity labels (0-9999)
            dataset_name: Name of dataset
            output_dir: Directory to save images
            num_samples: Number of samples to save (default: 5)
            seed: Random seed for reproducibility (default: 42)
        """
        if len(images) == 0:
            print(f"  ⚠ No images to save for {dataset_name}")
            return
        
        # Determine actual number of samples
        actual_num_samples = min(num_samples, len(images))
        
        # Create output subdirectory
        samples_dir = os.path.join(output_dir, "sanity_check_samples")
        os.makedirs(samples_dir, exist_ok=True)
        
        # Set random seed
        rng = np.random.RandomState(seed)
        
        # Select random positions
        if actual_num_samples < len(images):
            selected_positions = rng.choice(len(images), size=actual_num_samples, replace=False)
            selected_positions = sorted(selected_positions)
        else:
            selected_positions = list(range(len(images)))
        
        # Save images with metadata
        saved_count = 0
        for i, pos in enumerate(selected_positions):
            img = images[pos]
            lmdb_idx = lmdb_indices[pos]
            label = labels[pos]
            
            # Validate and convert image format
            if img.dtype != np.uint8:
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                else:
                    img = img.astype(np.uint8)
            
            # Ensure RGB
            if len(img.shape) == 2:
                img = np.stack([img, img, img], axis=-1)
            elif len(img.shape) == 3 and img.shape[2] == 1:
                img = np.concatenate([img, img, img], axis=-1)
            
            # Filename with LMDB index and identity label
            filename = f"{dataset_name}_sample_{i}_lmdbidx{lmdb_idx}_label{label}.jpg"
            filepath = os.path.join(samples_dir, filename)
            
            try:
                pil_img = Image.fromarray(img)
                pil_img.save(filepath, quality=95)
                saved_count += 1
            except Exception as e:
                print(f"  ⚠ Failed to save {filename}: {e}")
        
        print(f"  ✓ Saved {saved_count} sample images for {dataset_name} to {samples_dir}")


