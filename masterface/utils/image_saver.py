"""
Image saving utility for matched images per cluster.
"""
import os
import numpy as np
from PIL import Image
from masterface.utils.image_utils import ImageUtils

class ImageSaver:
    """Handles saving matched images per cluster."""
    
    def __init__(self, results_base_dir):
        """
        Initialize the image saver.
        
        Args:
            results_base_dir: Base directory for results (e.g., io/results/model_name_timestamp)
        """
        self.results_base_dir = results_base_dir
        self.cluster_images_dir = os.path.join(results_base_dir, 'cluster_images')
    
    def setup_cluster_directories(self, cluster_count, seed):
        """
        Create directory structure for saving cluster images.
        
        Args:
            cluster_count: Number of clusters
            seed: Random seed for naming
            
        Returns:
            Base cluster images directory path
        """
        # Create main cluster images directory
        if not os.path.exists(self.cluster_images_dir):
            os.makedirs(self.cluster_images_dir)
        
        # Create directories for each cluster
        for cluster_idx in range(cluster_count):
            cluster_dir = os.path.join(self.cluster_images_dir, f'cluster_{cluster_idx}')
            matched_dir = os.path.join(cluster_dir, 'matched')
            
            for directory in [cluster_dir, matched_dir]:
                if not os.path.exists(directory):
                    os.makedirs(directory)
        
        return self.cluster_images_dir
    
    def save_matched_images_combined(self, cluster_idx, matched_results, p_set_indices, 
                                   raw_images, secondary_p_images, seed):
        """
        Save matched images from both dataset and secondary sources.
        
        Args:
            cluster_idx: Index of the cluster
            matched_results: List of boolean values indicating which images were matched
            p_set_indices: Indices of P-set images in original dataset
            raw_images: Raw image data from dataset
            secondary_p_images: Raw secondary match images
            seed: Random seed for naming
        """
        if matched_results is None or len(matched_results) == 0:
            return
            
        matched_dir = os.path.join(self.cluster_images_dir, f'cluster_{cluster_idx}', 'matched')
        
        dataset_count = len(p_set_indices) if p_set_indices is not None else 0
        secondary_count = len(secondary_p_images) if secondary_p_images is not None else 0
        
        saved_count = 0
        
        # Save dataset images (first part of results)
        for i in range(min(dataset_count, len(matched_results))):
            if matched_results[i] == 1:  # Image was matched
                original_image_idx = p_set_indices[i]
                image_data = raw_images[original_image_idx]
                
                image_data_uint8 = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(image_data)
                pil_image = Image.fromarray(image_data_uint8)
                
                filename = f'matched_{saved_count:04d}_dataset_{original_image_idx:06d}_seed{seed}.png'
                filepath = os.path.join(matched_dir, filename)
                pil_image.save(filepath)
                saved_count += 1
        
        # Save secondary images (remaining part of results)
        secondary_start_idx = dataset_count
        for i in range(secondary_count):
            result_idx = secondary_start_idx + i
            if result_idx < len(matched_results) and matched_results[result_idx] == 1:
                image_data = secondary_p_images[i]
                
                image_data_uint8 = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(image_data)
                pil_image = Image.fromarray(image_data_uint8)
                
                filename = f'matched_{saved_count:04d}_secondary_{i:06d}_seed{seed}.png'
                filepath = os.path.join(matched_dir, filename)
                pil_image.save(filepath)
                saved_count += 1
        
        print(f"Cluster {cluster_idx}: Saved {saved_count} matched images ({dataset_count} from dataset, {secondary_count} secondary)")
    
    def save_cluster_images(self, cluster_idx, matched_results,
                           p_set_indices, raw_images, seed,
                           secondary_p_images=None):
        """
        Save matched images for a cluster.
        
        Args:
            cluster_idx: Index of the cluster
            matched_results: Results from P-set coverage testing  
            p_set_indices: Indices of P-set images in original dataset
            raw_images: Raw image data from dataset
            secondary_p_images: Raw secondary match images
            seed: Random seed for naming
        """
        # Save matched images (from P-set) if available
        if matched_results is not None and len(matched_results) > 0:
            self.save_matched_images_combined(
                cluster_idx, matched_results, p_set_indices, raw_images, 
                secondary_p_images, seed
            )
