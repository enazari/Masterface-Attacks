"""
Manages the second phase of the attack (image derivation).
"""
import os
import torch
import numpy as np
from PIL import Image
from masterface.utils.image_utils import ImageUtils
from masterface.utils.image_saver import ImageSaver
from masterface.metrics.clustering_stats import ClusterStatistics
from masterface.attack.image_deriver import PyTorchImageDeriver, TensorflowImageDeriver

class PhaseTwoManager:
    """Manages the second phase of the attack (image derivation)."""
    
    def __init__(self, image_deriver, coverage_calculator, result_logger, img_size, img_unnormalizer_function, embedding_dim, save_matched_images=False, data_manager=None, flip_test_for_masterface=False, detector='mtcnn', phase2_retinaface_margin=100, source_face_embedding=None, distance_func=None, img_normalizer_function=None, phase3_iterations=0, phase3_lr=0.01, phase3_perturbation_limit=0.0):
        """
        Initialize the phase two manager.

        Args:
            image_deriver: ImageDeriver instance
            coverage_calculator: CoverageCalculator instance
            result_logger: ResultLogger instance
            img_size: Size of the images
            img_unnormalizer_function: Function to unnormalize images
            embedding_dim: The dimension of the embeddings produced by the face_mapper_model.
            save_matched_images: Whether to save matched images per cluster
            data_manager: DataManager instance for accessing raw images
            flip_test_for_masterface: If True, use flip test for masterface embedding extraction
            detector: Face detector to use ('mtcnn', 'retinaface', 'dlib')
            phase2_retinaface_margin: Margin (in pixels) to add around image before RetinaFace
                detection. Set to 0 to disable margin padding. Default: 100.
            source_face_embedding: Embedding of the original source face for distance calculation
            distance_func: Distance function to use for calculating distance to source face
            img_normalizer_function: Function to normalize images
            phase3_iterations: Number of Phase 3 optimization iterations. Phase 3 runs after
                Phase 2 and optimizes through the full evaluation pipeline (RetinaFace detection
                + alignment + model) to reduce embedding drift. Set to 0 to disable.
                Recommended: 50-100. Default: 0.
            phase3_lr: Learning rate for Phase 3 optimization. Default: 0.01.
            phase3_perturbation_limit: Max allowed deviation from Phase 2 output during Phase 3.
                Set to 0 to disable clamping. Recommended: 0.02-0.05. Default: 0.0.
        """
        self.image_deriver = image_deriver
        self.coverage_calculator = coverage_calculator
        self.result_logger = result_logger
        self.img_size = img_size
        self.img_unnormalizer_function = img_unnormalizer_function
        self.img_normalizer_function = img_normalizer_function
        self.embedding_dim = embedding_dim # Store embedding dimension
        self.flip_test_for_masterface = flip_test_for_masterface
        self.detector = detector  # Store detector configuration
        self.phase2_retinaface_margin = phase2_retinaface_margin  # Margin for RetinaFace detection
        self.phase3_iterations = phase3_iterations  # Phase 3 iterations
        self.phase3_lr = phase3_lr  # Phase 3 learning rate
        self.phase3_perturbation_limit = phase3_perturbation_limit  # Phase 3 perturbation limit
        self.source_face_embedding = source_face_embedding
        self.distance_func = distance_func
        
        # Image saving functionality
        self.save_matched_images = save_matched_images
        self.data_manager = data_manager
        self.image_saver = None
        self.cluster_statistics = None
        
        if self.save_matched_images and data_manager:
            self.image_saver = ImageSaver(self.result_logger.dir_config)
            self.cluster_statistics = ClusterStatistics()
    
    def _extract_embedding_from_processed_image(self, gen_img_normalized_np, face_mapper_model):
        """
        Extract embedding from a processed image.
        
        Args:
            gen_img_normalized_np: Normalized image as NumPy array (B, H, W, C)
            face_mapper_model: The loaded face mapper model
            
        Returns:
            Embedding as NumPy array
        """
        is_pytorch = isinstance(face_mapper_model, torch.nn.Module)
        
        if is_pytorch:
            # Convert NumPy (B, H, W, C) to PyTorch Tensor (B, C, H, W)
            gen_img_tensor = torch.from_numpy(gen_img_normalized_np).permute(0, 3, 1, 2).float()
            device = next(face_mapper_model.parameters()).device
            gen_img_tensor = gen_img_tensor.to(device)
            
            with torch.no_grad():
                reconstructed_tensor = face_mapper_model(gen_img_tensor)
            
            reconstructed = reconstructed_tensor.cpu().numpy()
        else:  # TensorFlow/Keras
            reconstructed_tf = face_mapper_model(gen_img_normalized_np)
            reconstructed = reconstructed_tf.numpy()
        
        return reconstructed

    def _extract_direct_embedding(self, img_np, normalizer_function, face_mapper_model):
        """
        Extract embedding directly from normalized image without detection.

        Args:
            img_np: Normalized image (H, W, C) numpy array
            normalizer_function: Function to normalize (no-op if already normalized)
            face_mapper_model: Face mapper model

        Returns:
            Embedding as numpy array (1, embedding_dim)
        """
        # Image is already normalized, just add batch dimension
        img_batch = img_np.reshape(1, self.img_size, self.img_size, 3)

        # Ensure it's float32
        if img_batch.dtype != np.float32:
            img_batch = img_batch.astype(np.float32)

        # Extract embedding
        embedding = self._extract_embedding_from_processed_image(img_batch, face_mapper_model)

        return embedding

    def _calculate_distance(self, emb1, emb2):
        """
        Calculate distance between two embeddings, handling shape normalization.

        Returns:
            float: Distance value or None if calculation not possible
        """
        if emb1 is None or emb2 is None or self.distance_func is None:
            return None

        # Ensure proper shape (1, embedding_dim)
        e1 = emb1.reshape(1, -1) if emb1.ndim == 1 else emb1
        e2 = emb2.reshape(1, -1) if emb2.ndim == 1 else emb2

        dist = self.distance_func(e1, e2)

        # Extract scalar
        if hasattr(dist, 'item'):
            return dist.item()
        elif isinstance(dist, np.ndarray):
            return float(dist.flatten()[0])
        else:
            return float(dist)

    def reconstruct_embedding(self, generated_img, normalizer_function, face_mapper_model, cluster_index=None):
        """
        Reconstruct embedding from a generated image (NumPy array H,W,C).

        Args:
            generated_img: The generated image as a NumPy array (H, W, C format).
            normalizer_function: Function to normalize images.
            face_mapper_model: The loaded face mapper model (PyTorch nn.Module or TF/Keras Model).
            cluster_index: Optional cluster index for saving debug images.

        Returns:
            Reconstructed embedding as a NumPy array.
        """
        # --- Unnormalize and Prepare Image ---
        gen_img_unnormalized = self.img_unnormalizer_function(generated_img)
        gen_img_unnormalized = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(gen_img_unnormalized)

        # --- Capture padded image for visualization (RetinaFace only) ---
        if self.detector == 'retinaface' and self.phase2_retinaface_margin > 0:
            from masterface.detectors.cfp_preprocessing import resize_with_padding
            padded_img, _, _, _ = resize_with_padding(
                gen_img_unnormalized,
                target_size=250,
                margin=self.phase2_retinaface_margin
            )
            # Store for visualization
            self._last_padded_image = padded_img
        else:
            self._last_padded_image = None

        # --- Process with face detection using configured detector ---
        # Fail fast: if detector fails, raise error immediately (no fallback)
        # Pass margin for RetinaFace (only used when detector='retinaface')
        gen_img_detected = ImageUtils.detect_and_extract_face(
            gen_img_unnormalized,
            self.img_size,
            detector=self.detector,
            margin=self.phase2_retinaface_margin
        )
        print(f'{self.detector.upper()} detected a face in the Attacked Source Face image successfully.')
        
        # --- Save debug image (face mapper input) ---
        if cluster_index is not None:
            self._save_face_mapper_input(gen_img_detected, cluster_index)

        # Store evaluated face for pipeline visualization
        self._last_evaluated_face = gen_img_detected

        # Face is already resized by detect_and_extract_face()
        # Add batch dimension: (1, H, W, C)
        gen_img_batch = gen_img_detected.reshape(1, self.img_size, self.img_size, 3)

        # Convert back to float for normalization
        gen_img_batch_float = gen_img_batch.astype(np.float32) # Or float64 if required

        # --- Normalize ---
        gen_img_normalized_np = normalizer_function(gen_img_batch_float) # NumPy (B, H, W, C)

        # --- Get Embedding with optional flip test ---
        if self.flip_test_for_masterface:
            # Extract embedding from original image
            reconstructed_original = self._extract_embedding_from_processed_image(gen_img_normalized_np, face_mapper_model)
            
            # Flip image horizontally (flip along width axis=2 for (B, H, W, C))
            gen_img_flipped_np = np.flip(gen_img_normalized_np, axis=2).copy()  # Copy to make it contiguous
            
            # Extract embedding from flipped image
            reconstructed_flipped = self._extract_embedding_from_processed_image(gen_img_flipped_np, face_mapper_model)
            
            # Average the two embeddings
            reconstructed = (reconstructed_original + reconstructed_flipped) / 2.0
            
            # L2 normalize
            norm = np.linalg.norm(reconstructed)
            if norm > 0:
                reconstructed = reconstructed / norm
        else:
            # Standard embedding extraction without flip test
            reconstructed = self._extract_embedding_from_processed_image(gen_img_normalized_np, face_mapper_model)


        # --- Post-process Embedding ---
        # Ensure shape is (1, embedding_dim)
        if reconstructed.ndim == 1:
             reconstructed = reconstructed.reshape(1, -1)

        # Ensure the embedding dimension matches
        if reconstructed.shape[1] != self.embedding_dim:
            print(f"Warning: Reconstructed embedding dim ({reconstructed.shape[1]}) doesn't match expected ({self.embedding_dim}). Reshaping/padding might occur.")
            # Simple resize - consider alternatives if necessary
            reconstructed = np.resize(reconstructed, (1, self.embedding_dim))

        return reconstructed
    
    def _save_face_mapper_input(self, face_img, cluster_index):
        """
        Save the face image that will be fed to the face mapper for visual debugging.
        
        Args:
            face_img: Face image as numpy array (H, W, C), uint8
            cluster_index: Index of the cluster
        """
        debug_dir = os.path.join(self.result_logger.dir_config, 'face_mapper_inputs')
        os.makedirs(debug_dir, exist_ok=True)
        
        # Save the image
        img_path = os.path.join(debug_dir, f'cluster_{cluster_index:06d}.png')
        Image.fromarray(face_img).save(img_path)
        print(f'Saved face mapper input to: {img_path}')
    
    def extract_embedding_direct(self, generated_img, normalizer_function, face_mapper_model):
        """
        Extract embedding from generated image WITHOUT face detection.
        Skips the detect_and_extract_face step for minimal drift measurement.
        
        Args:
            generated_img: Generated image as NumPy array (H, W, C)
            normalizer_function: Function to normalize images
            face_mapper_model: Face mapper model
            
        Returns:
            Embedding as NumPy array (1, embedding_dim)
        """
        # Unnormalize
        gen_img_unnormalized = self.img_unnormalizer_function(generated_img)
        gen_img_unnormalized = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(gen_img_unnormalized)
        
        # Add batch dimension and convert to float
        gen_img_batch = gen_img_unnormalized.reshape(1, self.img_size, self.img_size, 3).astype(np.float32)
        
        # Normalize (without detection)
        gen_img_normalized = normalizer_function(gen_img_batch)
        
        # Extract embedding
        embedding = self._extract_embedding_from_processed_image(gen_img_normalized, face_mapper_model)
        
        # Ensure shape is (1, embedding_dim)
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        
        return embedding
    
    def _create_direct_logger(self):
        """Create a custom logger that writes to _coverages_direct.csv."""
        import copy
        direct_logger = copy.copy(self.result_logger)
        direct_logger.results_csv_file_name = '_coverages_direct.csv'
        return direct_logger
    
    def _calculate_distance(self, emb1, emb2):
        """Calculate distance between two embeddings."""
        if self.distance_func is None:
            return None
        
        emb1 = emb1.reshape(1, -1) if emb1.ndim == 1 else emb1
        emb2 = emb2.reshape(1, -1) if emb2.ndim == 1 else emb2
        dist = self.distance_func(emb1, emb2)
        
        if hasattr(dist, 'item'):
            return dist.item()
        elif isinstance(dist, np.ndarray):
            return float(dist.flatten()[0])
        return float(dist)
    
    def _calculate_metrics(self, embedding, data, labels):
        """Calculate coverage metrics for an embedding."""
        if data is None or len(data) == 0:
            return None
        
        if labels is not None:
            return self.coverage_calculator.calculate_identity_coverage_metrics(
                embedding, data=data, labels=labels
            )
        else:
            unlockeds, avg_dist, count = self.coverage_calculator.master_tester(embedding, data=data)
            total_instances = len(data)
            coverage_pct = (count / total_instances * 100.0) if total_instances > 0 else 0.0
            return {
                'total_identities': 0,
                'covered_instances_pct': coverage_pct,
                'covered_instances': count,
                'avg_distance': avg_dist
            }
    
    def _copy_phase1_results_to_direct(self, seed, cluster_count, direct_logger):
        """Copy Phase-1 results from regular CSV to direct CSV."""
        import csv
        # Read Phase-1 rows from regular _coverages.csv
        regular_csv = os.path.join(self.result_logger.dir_config, '_coverages.csv')
        
        if os.path.exists(regular_csv):
            with open(regular_csv, 'r') as f:
                reader = csv.reader(f)
                header = next(reader)
                
                # Copy all Phase-1 rows (including accumulation)
                phase1_rows = []
                for row in reader:
                    if row[0] in ['Phase-1', 'Accumulative'] and 'Phase-2' not in row[0]:
                        phase1_rows.append(row)
                
                # Write to direct CSV
                if phase1_rows:
                    direct_csv = os.path.join(direct_logger.dir_config, direct_logger.results_csv_file_name)
                    
                    with open(direct_csv, 'w') as out_f:
                        writer = csv.writer(out_f)
                        writer.writerow(header)
                        for row in phase1_rows:
                            writer.writerow(row)
    
    def _evaluate_and_save_source_face(self, source_face, normalizer_function, face_mapper_model,
                                        matchset, unseen_matchset, matchset_labels, unseen_matchset_labels,
                                        seed, cluster_count, direct_logger):
        """Evaluate the unchanged source face as a baseline."""
        print("\nEvaluating Source Face as baseline...")
        
        # Extract embedding from source face (it's already normalized)
        source_embedding = self._extract_embedding_from_processed_image(
            source_face.reshape(1, self.img_size, self.img_size, 3),
            face_mapper_model
        )
        
        # Calculate metrics (this may return zeros if source face doesn't match target identities)
        matchset_metrics = self._calculate_metrics(source_embedding, matchset, matchset_labels)
        unseen_metrics = self._calculate_metrics(source_embedding, unseen_matchset, unseen_matchset_labels) if unseen_matchset is not None else None
        
        # For baseline comparison, always calculate actual average distance to matchset
        # (even if no instances are "covered" by threshold)
        if matchset is not None and len(matchset) > 0:
            if matchset_metrics is None or matchset_metrics.get('avg_distance', -1.0) == -1.0:
                # Calculate actual average distance to all matchset instances
                distances = []
                matchset_reshaped = matchset.reshape(-1, matchset.shape[-1]) if len(matchset.shape) == 3 else matchset
                source_emb_reshaped = source_embedding.reshape(1, -1)
                for idx in range(len(matchset_reshaped)):
                    embedding = matchset_reshaped[idx].reshape(1, -1)
                    dist = self.distance_func(source_emb_reshaped, embedding)
                    if hasattr(dist, 'item'):
                        dist = dist.item()
                    elif isinstance(dist, np.ndarray):
                        dist = float(dist.flatten()[0])
                    else:
                        dist = float(dist)
                    distances.append(dist)
                
                actual_avg_distance = float(np.mean(distances)) if distances else -1.0
                
                # Update metrics with actual distance
                if matchset_metrics is None:
                    matchset_metrics = {'covered_instances': 0, 'covered_instances_pct': 0.0, 'total_identities': 0}
                matchset_metrics['avg_distance'] = actual_avg_distance
                
                print(f"  Source face: No instances covered within threshold")
                print(f"  Actual avg distance to matchset: {actual_avg_distance:.4f}")
        
        # Save as "Source-Face" row
        direct_logger.save_to_csv_local(
            pset_metrics=matchset_metrics,
            clstr_index=-2,  # Special index for source face
            clstr_count=cluster_count,
            method_name='Source-Face',
            seed=seed,
            ssim=-1,
            unseen_metrics=unseen_metrics,
            source_face_dist=0.0,  # Distance to itself is 0
            embedding_drift_dist=-1.0  # Not applicable
        )

    def create_pipeline_visualization(self, source_face, phase2_outputs, phase3_outputs,
                                      evaluated_faces, padded_images,
                                      target_embeddings, phase2_embeddings, phase3_embeddings,
                                      evaluated_embeddings, seed, cluster_count):
        """
        Create a visual representation of the attack pipeline showing actual images at each stage
        with embedding distances.

        Args:
            source_face: Original source face image (normalized H,W,C numpy array)
            phase2_outputs: List of Phase 2 output images (before Phase 3, H,W,C numpy)
            phase3_outputs: List of Phase 3 output images (after Phase 3 optimization, H,W,C numpy) or None
            evaluated_faces: List of final evaluated faces (after detection+alignment, H,W,C numpy)
            padded_images: List of padded images (250x250 with margins) or None
            target_embeddings: List of target embeddings from Phase 1
            phase2_embeddings: List of Phase 2 embeddings (direct extraction)
            phase3_embeddings: List of Phase 3 embeddings (direct extraction) or None
            evaluated_embeddings: List of evaluated embeddings (after detection+alignment)
            seed: Random seed
            cluster_count: Number of clusters
        """
        # Debug marker to verify function is called
        debug_marker_path = os.path.join(self.result_logger.dir_config, '_viz_debug.txt')
        with open(debug_marker_path, 'w') as f:
            f.write(f"Function called at {seed}\n")
            f.write(f"phase2_outputs: {len(phase2_outputs) if phase2_outputs else 0}\n")
            f.write(f"phase3_outputs: {len(phase3_outputs) if phase3_outputs else 0}\n")
            f.write(f"evaluated_faces: {len(evaluated_faces) if evaluated_faces else 0}\n")

        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

        try:
            # Debug checkpoint 1
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 1: Entered try block\n")

            # Only visualize first cluster to keep it simple
            if not phase2_outputs or len(phase2_outputs) == 0:
                print("Warning: No Phase 2 outputs to visualize. Skipping pipeline visualization.")
                return

            # Debug checkpoint 2
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 2: Phase 2 outputs exist\n")

            # Unnormalize images for display
            source_display = self.img_unnormalizer_function(source_face)
            phase2_display = self.img_unnormalizer_function(phase2_outputs[0])

            # Remove batch dimension if present (images may be (1, H, W, C) or (H, W, C))
            if source_display.ndim == 4 and source_display.shape[0] == 1:
                source_display = source_display.squeeze(0)
            if phase2_display.ndim == 4 and phase2_display.shape[0] == 1:
                phase2_display = phase2_display.squeeze(0)

            # Debug checkpoint 3
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 3: Images unnormalized\n")
                f.write(f"  source_display shape: {source_display.shape}\n")
                f.write(f"  phase2_display shape: {phase2_display.shape}\n")

            has_phase3 = phase3_outputs is not None and len(phase3_outputs) > 0
            if has_phase3:
                phase3_display = self.img_unnormalizer_function(phase3_outputs[0])
                if phase3_display.ndim == 4 and phase3_display.shape[0] == 1:
                    phase3_display = phase3_display.squeeze(0)

            # Evaluated face is already uint8 [0, 255] from detect_and_extract_face
            if evaluated_faces and len(evaluated_faces) > 0:
                eval_display = evaluated_faces[0]
                # eval_display should already be (H, W, C), but check just in case
                if eval_display.ndim == 4 and eval_display.shape[0] == 1:
                    eval_display = eval_display.squeeze(0)
            else:
                eval_display = None

            # Convert to uint8 [0, 255] using existing utility
            # Note: unnormalizer returns float32 in [0, 255] range, not [0, 1]
            source_display = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(source_display)
            phase2_display = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(phase2_display)
            if has_phase3:
                phase3_display = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(phase3_display)
            if eval_display is not None:
                eval_display = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(eval_display)

            # Debug checkpoint 4
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 4: Images converted to uint8\n")
                f.write(f"  source_display: dtype={source_display.dtype}, shape={source_display.shape}, range=[{source_display.min()}, {source_display.max()}]\n")
                f.write(f"  phase2_display: dtype={phase2_display.dtype}, shape={phase2_display.shape}, range=[{phase2_display.min()}, {phase2_display.max()}]\n")
                if has_phase3:
                    f.write(f"  phase3_display: dtype={phase3_display.dtype}, shape={phase3_display.shape}, range=[{phase3_display.min()}, {phase3_display.max()}]\n")
                if eval_display is not None:
                    f.write(f"  eval_display: dtype={eval_display.dtype}, shape={eval_display.shape}, range=[{eval_display.min()}, {eval_display.max()}]\n")

            # Calculate embedding distances
            source_emb = self.source_face_embedding.reshape(1, -1) if self.source_face_embedding is not None else None
            target_emb = target_embeddings[0].reshape(1, -1) if target_embeddings and len(target_embeddings) > 0 else None

            dist_source = self._calculate_distance(source_emb, target_emb) if source_emb is not None and target_emb is not None else None
            dist_phase2 = self._calculate_distance(phase2_embeddings[0], target_emb) if phase2_embeddings and len(phase2_embeddings) > 0 else None
            dist_phase3 = self._calculate_distance(phase3_embeddings[0], target_emb) if phase3_embeddings and len(phase3_embeddings) > 0 else None
            dist_eval = self._calculate_distance(evaluated_embeddings[0], target_emb) if evaluated_embeddings and len(evaluated_embeddings) > 0 else None

            # Check if padded images are available
            has_padding = padded_images is not None and len(padded_images) > 0
            if has_padding:
                padded_display = padded_images[0]  # Already uint8 [0, 255]

            # Create figure with appropriate number of stages
            num_stages = 5  # base: source, phase2, evaluated, padding, embedding
            if has_phase3:
                num_stages += 1  # add phase3
            if has_padding:
                num_stages += 1  # add padding stage

            fig, axes = plt.subplots(1, num_stages, figsize=(num_stages * 4, 5))

            # Debug checkpoint 5
            with open(debug_marker_path, 'a') as f:
                f.write(f"Checkpoint 5: Figure created with {num_stages} stages\n")

            # Stage 1: Source Face
            axes[0].imshow(source_display)
            axes[0].set_title('1. Source Face', fontsize=14, fontweight='bold')
            axes[0].axis('off')
            axes[0].text(0.5, -0.1, 'Original input image',
                        ha='center', va='top', transform=axes[0].transAxes,
                        fontsize=10, style='italic')
            if dist_source is not None:
                axes[0].text(0.5, -0.22, f'Distance to target: {dist_source:.4f}',
                            ha='center', va='top', transform=axes[0].transAxes,
                            fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # Stage 2: Phase 2 Output
            axes[1].imshow(phase2_display)
            axes[1].set_title('2. Phase 2 Output', fontsize=14, fontweight='bold', color='#FF8C00')
            axes[1].axis('off')
            iter_count = getattr(self.image_deriver, 'iteration_count', 'N')
            axes[1].text(0.5, -0.1, f'After gradient descent\n({iter_count} iterations)',
                        ha='center', va='top', transform=axes[1].transAxes,
                        fontsize=10, style='italic')
            if dist_phase2 is not None:
                axes[1].text(0.5, -0.22, f'Distance to target: {dist_phase2:.4f}',
                            ha='center', va='top', transform=axes[1].transAxes,
                            fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # Stage 3: Phase 3 Output (if available)
            stage_idx = 2
            if has_phase3:
                axes[stage_idx].imshow(phase3_display)
                axes[stage_idx].set_title('3. Phase 3 Output', fontsize=14, fontweight='bold', color='#6A0DAD')
                axes[stage_idx].axis('off')
                axes[stage_idx].text(0.5, -0.1, f'After Phase 3\n({self.phase3_iterations} iterations)',
                                    ha='center', va='top', transform=axes[stage_idx].transAxes,
                                    fontsize=10, style='italic')
                if dist_phase3 is not None:
                    axes[stage_idx].text(0.5, -0.22, f'Distance to target: {dist_phase3:.4f}',
                                        ha='center', va='top', transform=axes[stage_idx].transAxes,
                                        fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                stage_idx += 1

            # Stage 4: Padded Image (if available)
            if has_padding:
                axes[stage_idx].imshow(padded_display)
                axes[stage_idx].set_title(f'{stage_idx+1}. Padded Image', fontsize=14, fontweight='bold', color='#FF6B6B')
                axes[stage_idx].axis('off')
                axes[stage_idx].text(0.5, -0.1, f'With {self.phase2_retinaface_margin}px gray margins\n(250×250 for detection)',
                                    ha='center', va='top', transform=axes[stage_idx].transAxes,
                                    fontsize=9, style='italic')
                stage_idx += 1

            # Stage 5: Evaluated Face (after detection+alignment)
            if eval_display is not None:
                axes[stage_idx].imshow(eval_display)
                axes[stage_idx].set_title(f'{stage_idx+1}. Evaluated Face', fontsize=14, fontweight='bold', color='#DC143C')
                axes[stage_idx].axis('off')
                axes[stage_idx].text(0.5, -0.1, 'After RetinaFace\ndetection + alignment',
                                    ha='center', va='top', transform=axes[stage_idx].transAxes,
                                    fontsize=10, style='italic')
                if dist_eval is not None:
                    axes[stage_idx].text(0.5, -0.22, f'Distance to target: {dist_eval:.4f}',
                                        ha='center', va='top', transform=axes[stage_idx].transAxes,
                                        fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                stage_idx += 1

            # Stage 6: Final Embedding (text representation)
            axes[stage_idx].axis('off')
            axes[stage_idx].set_xlim(0, 1)
            axes[stage_idx].set_ylim(0, 1)

            # Draw embedding representation
            circle = plt.Circle((0.5, 0.6), 0.15, color='#4CAF50', ec='black', linewidth=3)
            axes[stage_idx].add_patch(circle)
            axes[stage_idx].text(0.5, 0.6, 'Embed', ha='center', va='center',
                               fontsize=12, fontweight='bold', color='white')
            axes[stage_idx].text(0.5, 0.35, f'{self.embedding_dim}-D vector', ha='center', va='center',
                               fontsize=10)
            axes[stage_idx].text(0.5, 0.2, 'Face Mapper\nExtraction', ha='center', va='center',
                               fontsize=9, style='italic', color='#555')
            axes[stage_idx].set_title(f'{stage_idx+1}. Final Embedding', fontsize=14, fontweight='bold', color='#4CAF50')

            # Overall title
            phase3_status = f" (Phase 3: {self.phase3_iterations} iters)" if has_phase3 else " (No Phase 3)"
            fig.suptitle(f'Attack Pipeline Visualization - Seed {seed}, Cluster 0{phase3_status}',
                        fontsize=16, fontweight='bold', y=0.98)

            # Add attack complete marker
            if has_phase3:
                fig.text(0.5, 0.02, '← ATTACK COMPLETE | EVALUATION →',
                        ha='center', va='bottom', fontsize=12, fontweight='bold',
                        color='red', bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFE6E6',
                                              edgecolor='red', linewidth=2))

            plt.tight_layout(rect=[0, 0.05, 1, 0.96])

            # Debug checkpoint 6
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 6: Figure complete, about to save\n")

            # Save to results directory
            save_path = os.path.join(self.result_logger.dir_config,
                                    f'pipeline_visualization_seed{seed}.png')

            # Debug checkpoint 7
            with open(debug_marker_path, 'a') as f:
                f.write(f"Checkpoint 7: Save path = {save_path}\n")

            plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')

            # Debug checkpoint 8
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 8: savefig completed\n")

            plt.close()

            # Debug checkpoint 9
            with open(debug_marker_path, 'a') as f:
                f.write("Checkpoint 9: pyplot closed\n")
                f.write(f"SUCCESS: File should exist at {save_path}\n")

            print(f"\n✓ Pipeline visualization saved to: {save_path}")

        except Exception as e:
            # Log error to debug file
            debug_marker_path = os.path.join(self.result_logger.dir_config, '_viz_debug.txt')
            with open(debug_marker_path, 'a') as f:
                f.write(f"\nEXCEPTION OCCURRED:\n")
                f.write(f"Error type: {type(e).__name__}\n")
                f.write(f"Error message: {e}\n")
                import traceback
                import io
                error_stream = io.StringIO()
                traceback.print_exc(file=error_stream)
                f.write(f"Traceback:\n{error_stream.getvalue()}\n")

            print(f"\n✗ ERROR: Failed to create pipeline visualization")
            print(f"  Error type: {type(e).__name__}")
            print(f"  Error message: {e}")
            print("\nFull traceback:")
            traceback.print_exc()
            print(f"\nError details saved to: {debug_marker_path}")

    def calculate_and_save_direct_embeddings(self, derived_images_list, candidate_embeddings_list,
                                              matchset, unseen_matchset, matchset_labels, unseen_matchset_labels,
                                              seed, cluster_count, normalizer_function, face_mapper_model, source_face):
        """
        Calculate and save direct embeddings (without face detection) to _coverages_direct.csv.
        
        Args:
            derived_images_list: List of tuples (cluster_index, derived_image)
            candidate_embeddings_list: List of tuples (cluster_index, candidate_embedding)
            matchset: Matchset embeddings
            unseen_matchset: Unseen matchset embeddings (or None)
            matchset_labels: Matchset labels (or None)
            unseen_matchset_labels: Unseen matchset labels (or None)
            seed: Random seed
            cluster_count: Total number of clusters
            normalizer_function: Function to normalize images
            face_mapper_model: Face mapper model
            source_face: Source face image (normalized)
        """
        print("\n" + "="*80)
        print("CALCULATING DIRECT EMBEDDINGS (without face detection)")
        print("="*80)
        
        # Create custom logger for direct CSV
        direct_logger = self._create_direct_logger()
        
        # Copy Phase-1 results from regular CSV
        self._copy_phase1_results_to_direct(seed, cluster_count, direct_logger)
        
        # Evaluate and save source face baseline
        self._evaluate_and_save_source_face(
            source_face, normalizer_function, face_mapper_model,
            matchset, unseen_matchset, matchset_labels, unseen_matchset_labels,
            seed, cluster_count, direct_logger
        )
        
        # Collect all direct embeddings for accumulative calculation
        direct_embeddings_list = []
        
        # Process each derived image
        for (cluster_index, derived_img), (ci, candidate_embedding) in zip(derived_images_list, candidate_embeddings_list):
            assert cluster_index == ci, f"Cluster index mismatch: {cluster_index} vs {ci}"
            
            print(f"\nProcessing direct embedding for cluster {cluster_index}/{cluster_count}")
            
            # Extract embedding directly (without face detection)
            direct_embedding = self.extract_embedding_direct(derived_img, normalizer_function, face_mapper_model)
            direct_embeddings_list.append(direct_embedding)
            
            # Calculate drift distance
            drift_dist = self._calculate_distance(candidate_embedding, direct_embedding)
            
            # Calculate source face distance
            source_embedding = self._extract_embedding_from_processed_image(
                source_face.reshape(1, self.img_size, self.img_size, 3),
                face_mapper_model
            )
            source_dist = self._calculate_distance(source_embedding, direct_embedding)
            
            # Calculate metrics
            matchset_metrics = self._calculate_metrics(direct_embedding, matchset, matchset_labels)
            unseen_metrics = self._calculate_metrics(direct_embedding, unseen_matchset, unseen_matchset_labels) if unseen_matchset is not None else None
            
            # Log results
            print(f"  Drift distance: {drift_dist:.6f}")
            print(f"  Source distance: {source_dist:.6f}")
            if matchset_metrics:
                print(f"  Matchset coverage: {matchset_metrics.get('covered_instances_pct', 0):.2f}%")
            
            # Save to direct CSV
            direct_logger.save_to_csv_local(
                pset_metrics=matchset_metrics,
                clstr_index=cluster_index,
                clstr_count=cluster_count,
                method_name='Phase-2-Direct',
                seed=seed,
                ssim=-1,  # SSIM not applicable for direct embeddings
                unseen_metrics=unseen_metrics,
                source_face_dist=source_dist,
                embedding_drift_dist=drift_dist
            )
        
        # Calculate and save accumulative metrics
        if matchset_labels is not None:
            acc_matchset_metrics = self.coverage_calculator.calculate_accumulative_identity_coverage_metrics(
                direct_embeddings_list, data=matchset, labels=matchset_labels)
        else:
            # Fallback: use best embedding
            best_embedding = direct_embeddings_list[0]
            best_coverage = 0
            for embedding in direct_embeddings_list:
                _, _, count = self.coverage_calculator.master_tester(embedding, data=matchset)
                if count > best_coverage:
                    best_coverage = count
                    best_embedding = embedding
            _, avg_dist, count = self.coverage_calculator.master_tester(best_embedding, data=matchset)
            acc_matchset_metrics = {'covered_instances': count, 'avg_distance': avg_dist}
        
        acc_unseen_metrics = None
        if unseen_matchset is not None and len(unseen_matchset) > 0:
            if unseen_matchset_labels is not None:
                acc_unseen_metrics = self.coverage_calculator.calculate_accumulative_identity_coverage_metrics(
                    direct_embeddings_list, data=unseen_matchset, labels=unseen_matchset_labels)
            else:
                best_embedding = direct_embeddings_list[0]
                best_coverage = 0
                for embedding in direct_embeddings_list:
                    _, _, count = self.coverage_calculator.master_tester(embedding, data=unseen_matchset)
                    if count > best_coverage:
                        best_coverage = count
                        best_embedding = embedding
                _, avg_dist, count = self.coverage_calculator.master_tester(best_embedding, data=unseen_matchset)
                acc_unseen_metrics = {'covered_instances': count, 'avg_distance': avg_dist}
        
        # Save accumulation row
        direct_logger.save_to_csv_local(
            pset_metrics=acc_matchset_metrics,
            clstr_index=-1,  # -1 indicates accumulative row
            clstr_count=cluster_count,
            method_name='Accumulative',
            seed=seed,
            ssim=-1,
            unseen_metrics=acc_unseen_metrics,
            embedding_drift_dist=None  # Not applicable for accumulative
        )
        
        print("\n" + "="*80)
        print(f"Direct embeddings saved to: {os.path.join(direct_logger.dir_config, direct_logger.results_csv_file_name)}")
        print("="*80 + "\n")

    def _run_phase3(self, optimized_img_np, target_embedding,
                    phase3_iterations, phase3_lr, phase3_perturbation_limit=0.0):
        """
        Phase 3: Optimize through full evaluation pipeline to reduce embedding drift.

        Args:
            optimized_img_np: Phase 2 output (H, W, C) numpy array, normalized
            target_embedding: Target embedding (N, emb_dim) numpy array
            phase3_iterations: Number of Phase 3 iterations
            phase3_lr: Learning rate for Phase 3
            phase3_perturbation_limit: Max allowed deviation from Phase 2 output (0 = no limit)

        Returns:
            Phase 3 output image (H, W, C) numpy array, normalized
        """
        import torch

        # Only apply for RetinaFace + PyTorch models
        if self.detector != 'retinaface':
            return optimized_img_np

        if not isinstance(self.image_deriver, PyTorchImageDeriver):
            return optimized_img_np

        # Compute M from Phase 2 output (not source face)
        from masterface.detectors.differentiable_alignment import (
            precompute_eval_alignment_matrix,
            infer_normalization_params,
            DifferentiablePreprocessPipeline
        )

        try:
            M_eval = precompute_eval_alignment_matrix(
                source_face_normalized=optimized_img_np,
                unnormalizer_fn=self.img_unnormalizer_function,
                img_size=self.img_size,
                margin=self.phase2_retinaface_margin
            )

            norm_params = infer_normalization_params(
                normalizer_fn=self.img_normalizer_function,
                unnormalizer_fn=self.img_unnormalizer_function
            )

            eval_pipeline = DifferentiablePreprocessPipeline(
                M_eval=M_eval,
                unnorm_scale=norm_params['unnorm_scale'],
                unnorm_bias=norm_params['unnorm_bias'],
                norm_scale_per_pixel=norm_params['norm_scale_per_pixel'],
                norm_bias=norm_params['norm_bias'],
                input_size=self.img_size,
                output_size=self.img_size
            ).to(self.image_deriver.device)

            # Convert to tensor with requires_grad
            x_refined = torch.from_numpy(optimized_img_np).permute(2, 0, 1).unsqueeze(0).float()
            x_refined = x_refined.to(self.image_deriver.device).requires_grad_(True)

            # Store Phase 2 output as baseline for perturbation clamping
            phase2_output_tensor = x_refined.data.clone()

            target_tensor = torch.from_numpy(target_embedding).float().to(self.image_deriver.device)

            # Initialize optimizer
            optimizer = torch.optim.Adam([x_refined], lr=phase3_lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=phase3_iterations
            )

            # Phase 3 optimization loop
            for i in range(phase3_iterations):
                optimizer.zero_grad()

                # Full evaluation pipeline: unnormalize → warp(M) → normalize → model
                x_eval = eval_pipeline(x_refined)
                embedding = self.image_deriver.face_mapper(x_eval)

                # Compute drift loss
                loss = self.image_deriver.deriveImg_loss_function(embedding, target_tensor)

                # Backprop and update
                loss.backward()
                optimizer.step()
                scheduler.step()

                # Clamp perturbations relative to Phase 2 output
                if phase3_perturbation_limit > 0:
                    x_refined.data = torch.clamp(
                        x_refined.data,
                        phase2_output_tensor - phase3_perturbation_limit,
                        phase2_output_tensor + phase3_perturbation_limit
                    )

                if (i + 1) % 20 == 0:
                    print(f"  Phase 3 iter {i+1}/{phase3_iterations}: loss = {loss.item():.4f}")

            # Convert back to numpy
            refined_np = x_refined.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()

            return refined_np

        except Exception as e:
            print(f"  Warning: Phase 3 failed: {e}")
            return optimized_img_np

    def run_derivation_phase(self, candidate_embeddings, matchset, 
                             seed, normalizer_function, face_mapper_model, source_face,
                             matchset_indices=None, secondary_matchset_images=None,
                             cfp_unseen_embeddings=None, unseen_datasets_embeddings_dict=None, unseen_matchset=None,
                             matchset_labels=None, unseen_matchset_labels=None):
        """
        Run the image derivation phase.
        
        Args:
            candidate_embeddings: Candidate embeddings to derive images from
            matchset: P-set data
            seed: Random seed
            normalizer_function: Function to normalize images
            face_mapper_model: Model to extract embeddings
            source_face: Source face for derivation
            matchset_indices: Indices of P-set images in original dataset (for image saving)
            secondary_matchset_images: Raw secondary match images (for image saving)
            cfp_unseen_embeddings: (deprecated) Use unseen_datasets_embeddings_dict instead
            unseen_datasets_embeddings_dict: Dict of unseen dataset embeddings {'cfp': emb, 'casia-webface': emb}
            matchset_labels: Identity labels for matchset (for identity-level metrics)
            unseen_matchset_labels: Identity labels for unseen matchset (for identity-level metrics)
            
        Returns:
            None
        """
        # Store labels for use in coverage calculation
        self.matchset_labels = matchset_labels
        self.unseen_matchset_labels = unseen_matchset_labels
        unlockeds_pset_with_face = []
        unlockeds_unseen_with_face = []  # Collect unseen matchset unlockeds for accumulated coverage
        derived_images = []  # Collect all derived images for accumulative coverage
        derived_images_list = []  # List of tuples (cluster_index, derived_image) for direct embeddings
        candidate_embeddings_list = []  # List of tuples (cluster_index, candidate_embedding) for direct embeddings

        # Track images for pipeline visualization
        phase2_outputs = []  # Images after Phase 2 (before Phase 3)
        phase3_outputs = []  # Images after Phase 3 optimization
        evaluated_faces = []  # Images after detection+alignment
        padded_images = []  # Images with padding before detection (RetinaFace only)

        # Track embeddings for distance calculation
        target_embeddings = []  # Target embeddings from Phase 1
        phase2_embeddings = []  # Embeddings from Phase 2 images (direct)
        phase3_embeddings = []  # Embeddings from Phase 3 images (direct)
        evaluated_embeddings = []  # Embeddings from evaluated faces

        cluster_count = len(candidate_embeddings)
        method_name = 'Phase-2'
        
        for index, candidate_embedding in enumerate(candidate_embeddings):
            # Generate image from embedding
            gen_img = self.image_deriver.deriveImg(candidate_embedding)
            
            # --- Convert gen_img to NumPy H,W,C format ---
            if isinstance(self.image_deriver, PyTorchImageDeriver):
                # PyTorch output is tensor: (B, C, H, W) on device
                # Convert to NumPy: (H, W, C)
                gen_img_np = gen_img.squeeze(0).permute(1, 2, 0).cpu().numpy()
            elif isinstance(self.image_deriver, TensorflowImageDeriver):
                # TensorFlow output is tensor: (B, H, W, C)
                # Convert to NumPy: (H, W, C)
                gen_img_np = gen_img.numpy().squeeze(0)
            else: # Should not happen if deriver is one of the known types
                raise TypeError(f"Unknown image deriver type: {type(self.image_deriver)}")

            # Capture Phase 2 output for visualization
            phase2_outputs.append(gen_img_np.copy())
            target_embeddings.append(candidate_embedding.copy())

            # Extract Phase 2 embedding (direct, no detection)
            phase2_emb = self._extract_direct_embedding(
                gen_img_np,
                normalizer_function,
                face_mapper_model
            )
            phase2_embeddings.append(phase2_emb)

            # --- Apply Phase 3 if enabled (RetinaFace only) ---
            if hasattr(self, 'phase3_iterations') and self.phase3_iterations > 0:
                print(f"\nApplying Phase 3 to cluster {index}...")
                gen_img_np = self._run_phase3(
                    optimized_img_np=gen_img_np,
                    target_embedding=candidate_embedding,
                    phase3_iterations=self.phase3_iterations,
                    phase3_lr=self.phase3_lr,
                    phase3_perturbation_limit=self.phase3_perturbation_limit
                )
                print(f"  Phase 3 complete.")
                # Capture Phase 3 output for visualization
                phase3_outputs.append(gen_img_np.copy())

                # Extract Phase 3 embedding (direct, no detection)
                phase3_emb = self._extract_direct_embedding(
                    gen_img_np,
                    normalizer_function,
                    face_mapper_model
                )
                phase3_embeddings.append(phase3_emb)

            # Save generated image and calculate SSIM
            ssim = self.result_logger.save_imgs(
                cluster_index=index,
                method_name=method_name,
                generator_input=gen_img_np,
                cluster_count=cluster_count,
                seed=seed,
                img_size=self.img_size,
                img_unnormalizer_function=self.img_unnormalizer_function,
                source_face=source_face
            )
            
            # Reconstruct embedding from generated image (gen_img_np is H,W,C numpy)
            reconstructed = self.reconstruct_embedding(
                generated_img=gen_img_np, # Pass the H,W,C numpy array
                normalizer_function=normalizer_function,
                face_mapper_model=face_mapper_model,
                cluster_index=index
            )

            # Capture evaluated face for visualization (the aligned face after detection)
            if hasattr(self, '_last_evaluated_face') and self._last_evaluated_face is not None:
                evaluated_faces.append(self._last_evaluated_face.copy())

            # Capture evaluated embedding
            evaluated_embeddings.append(reconstructed.copy())

            # Capture padded image if available (RetinaFace only)
            if hasattr(self, '_last_padded_image') and self._last_padded_image is not None:
                padded_images.append(self._last_padded_image.copy())

            # Calculate embedding drift (distance between target and reconstructed embeddings)
            embedding_drift_dist = None
            if self.distance_func is not None:
                # Ensure both embeddings are properly shaped
                emb1 = candidate_embedding.reshape(1, -1) if candidate_embedding.ndim == 1 else candidate_embedding
                emb2 = reconstructed.reshape(1, -1) if reconstructed.ndim == 1 else reconstructed
                embedding_drift_dist = self.distance_func(emb1, emb2)
                # Extract scalar if it's an array
                if hasattr(embedding_drift_dist, 'item'):
                    embedding_drift_dist = embedding_drift_dist.item()
                elif isinstance(embedding_drift_dist, np.ndarray):
                    embedding_drift_dist = float(embedding_drift_dist.flatten()[0])
                else:
                    embedding_drift_dist = float(embedding_drift_dist)
            
            # Store derived image for accumulative coverage calculation
            derived_images.append(gen_img_np)
            
            # Store for direct embeddings calculation
            derived_images_list.append((index, gen_img_np))
            candidate_embeddings_list.append((index, candidate_embedding))
            
            # Calculate coverage with identity-level metrics
            if hasattr(self, 'matchset_labels') and self.matchset_labels is not None:
                matchset_metrics = self.coverage_calculator.calculate_identity_coverage_metrics(
                    reconstructed, data=matchset, labels=self.matchset_labels)
                # For backward compatibility with return value
                unlockeds_for_this_cluster_pset = None
            else:
                # Fallback to old method if labels not available
                unlockeds_for_this_cluster_pset, p_avg_of_dists, p_count_of_locks = \
                    self.coverage_calculator.master_tester(reconstructed, data=matchset)
                # Calculate total_identities and coverage_pct manually
                total_instances = len(matchset)
                coverage_pct = (p_count_of_locks / total_instances * 100.0) if total_instances > 0 else 0.0
                matchset_metrics = {
                    'total_identities': 0,  # Unknown without labels
                    'covered_instances_pct': coverage_pct,
                    'covered_instances': p_count_of_locks,
                    'avg_distance': p_avg_of_dists
                }
            
            
            # Test against unseen matchset if provided
            unseen_metrics = None
            unseen_unlockeds = None
            
            if unseen_matchset is not None and len(unseen_matchset) > 0:
                if hasattr(self, 'unseen_matchset_labels') and self.unseen_matchset_labels is not None:
                    unseen_metrics = self.coverage_calculator.calculate_identity_coverage_metrics(
                        reconstructed, data=unseen_matchset, labels=self.unseen_matchset_labels)
                else:
                    # Fallback to old method
                    unseen_unlockeds, unseen_avg_of_dists, unseen_count_of_locks = \
                        self.coverage_calculator.master_tester(reconstructed, data=unseen_matchset)
                    # Calculate total_identities and coverage_pct manually
                    total_instances = len(unseen_matchset)
                    coverage_pct = (unseen_count_of_locks / total_instances * 100.0) if total_instances > 0 else 0.0
                    unseen_metrics = {
                        'total_identities': 0,  # Unknown without labels
                        'covered_instances_pct': coverage_pct,
                        'covered_instances': unseen_count_of_locks,
                        'avg_distance': unseen_avg_of_dists
                    }
                
                print(f"  Unseen matchset: {unseen_metrics['covered_instances']}/{len(unseen_matchset)} covered, "
                      f"avg_dist={unseen_metrics['avg_distance']:.4f}")
            
            # Calculate distance to source face embedding
            source_face_dist = None
            if self.source_face_embedding is not None and self.distance_func is not None:
                # Ensure embeddings are properly shaped for distance calculation
                emb1 = reconstructed.reshape(1, -1) if reconstructed.ndim == 1 else reconstructed
                emb2 = self.source_face_embedding.reshape(1, -1) if self.source_face_embedding.ndim > 2 else self.source_face_embedding
                source_face_dist = self.distance_func(emb1, emb2)
                # Extract scalar if it's an array
                if hasattr(source_face_dist, 'item'):
                    source_face_dist = source_face_dist.item()
                elif isinstance(source_face_dist, np.ndarray):
                    source_face_dist = float(source_face_dist.flatten()[0])
                else:
                    source_face_dist = float(source_face_dist)
            
            # Save results to CSV with new metrics
            self.result_logger.save_to_csv_local(
                pset_metrics=matchset_metrics,
                clstr_index=index,
                clstr_count=cluster_count,
                method_name=method_name,
                seed=seed,
                ssim=ssim,
                unseen_metrics=unseen_metrics,
                source_face_dist=source_face_dist,
                embedding_drift_dist=embedding_drift_dist
            )
            
            # Save matched images if enabled (Phase 2 results)
            if self.save_matched_images and self.image_saver and matchset_indices is not None:
                try:
                    # Setup directory structure on first cluster
                    if index == 0:
                        self.image_saver.setup_cluster_directories(cluster_count, seed)
                        print(f"Image saving enabled: Created directories for {cluster_count} clusters")
                    
                    # Get raw images for saving
                    raw_images = self.data_manager.get_raw_images_by_indices(list(range(len(self.data_manager.all_faces))))
                    
                    # Save images for this cluster based on Phase 2 coverage results
                    self.image_saver.save_cluster_images(
                        cluster_idx=index,
                        matched_results=unlockeds_for_this_cluster_pset,
                        p_set_indices=matchset_indices if matchset_indices is not None and len(matchset_indices) > 0 else [],
                        raw_images=raw_images,
                        secondary_p_images=secondary_matchset_images if secondary_matchset_images is not None and len(secondary_matchset_images) > 0 else [],
                        seed=seed
                    )
                except Exception as e:
                    print(f"Warning: Failed to save images for cluster {index}: {e}")
            
            # Store results
            unlockeds_pset_with_face.append(unlockeds_for_this_cluster_pset)
            
            # Store unseen results if available
            if unseen_unlockeds is not None:
                unlockeds_unseen_with_face.append(unseen_unlockeds)
        
        # Save global coverage results (only if using old unlockeds format)
        # When using identity-level metrics, unlockeds are None
        if unlockeds_pset_with_face and unlockeds_pset_with_face[0] is not None:
            self.result_logger.save_to_csv_global(
                pset_unlockeds=unlockeds_pset_with_face,
                method_name=method_name,
                clstr_count=cluster_count,
                seed=seed,
                unseen_unlockeds=unlockeds_unseen_with_face if len(unlockeds_unseen_with_face) > 0 else None,
                unseen_size=len(unseen_matchset) if unseen_matchset is not None and len(unseen_matchset) > 0 else 0
            )
        else:
            # For identity-level metrics, compute accumulative coverage (union across all derived images)
            # Generate embeddings from all derived images
            embeddings_list = []
            for idx, derived_img in enumerate(derived_images):
                # Use reconstruct_embedding to get embedding from derived image
                embedding = self.reconstruct_embedding(
                    generated_img=derived_img,
                    normalizer_function=normalizer_function,
                    face_mapper_model=face_mapper_model,
                    cluster_index=idx
                )
                embeddings_list.append(embedding)
            
            # Compute accumulative metrics (counts each instance only once)
            if hasattr(self, 'matchset_labels') and self.matchset_labels is not None:
                acc_matchset_metrics = self.coverage_calculator.calculate_accumulative_identity_coverage_metrics(
                    embeddings_list, data=matchset, labels=self.matchset_labels)
            else:
                # Old method doesn't support accumulative, just use best embedding
                best_embedding = embeddings_list[0]
                best_coverage = 0
                for embedding in embeddings_list:
                    _, _, count = self.coverage_calculator.master_tester(embedding, data=matchset)
                    if count > best_coverage:
                        best_coverage = count
                        best_embedding = embedding
                _, avg_dist, count = self.coverage_calculator.master_tester(best_embedding, data=matchset)
                acc_matchset_metrics = {'covered_instances': count, 'avg_distance': avg_dist}
            
            
            acc_unseen_metrics = None
            if unseen_matchset is not None and len(unseen_matchset) > 0:
                if hasattr(self, 'unseen_matchset_labels') and self.unseen_matchset_labels is not None:
                    acc_unseen_metrics = self.coverage_calculator.calculate_accumulative_identity_coverage_metrics(
                        embeddings_list, data=unseen_matchset, labels=self.unseen_matchset_labels)
                else:
                    best_embedding = embeddings_list[0]
                    best_coverage = 0
                    for embedding in embeddings_list:
                        _, _, count = self.coverage_calculator.master_tester(embedding, data=unseen_matchset)
                        if count > best_coverage:
                            best_coverage = count
                            best_embedding = embedding
                    _, avg_dist, count = self.coverage_calculator.master_tester(best_embedding, data=unseen_matchset)
                    acc_unseen_metrics = {'covered_instances': count, 'avg_distance': avg_dist}
            
            # Save accumulative row to CSV
            self.result_logger.save_to_csv_local(
                pset_metrics=acc_matchset_metrics,
                clstr_index=-1,  # -1 indicates accumulative row
                clstr_count=cluster_count,
                method_name='Accumulative',
                seed=seed,
                ssim=-1,  # No single SSIM for accumulative
                unseen_metrics=acc_unseen_metrics,
                embedding_drift_dist=None  # Not applicable for accumulative
            )
        
        # Calculate and save detailed cluster statistics if image saving is enabled
        if self.save_matched_images and self.cluster_statistics:
            try:
                print("Calculating and saving cluster statistics...")
                
                # For now, we'll use Phase 2 results for both phases since we don't have Phase 1 results here
                # This is a simplified implementation - in a full implementation, Phase 1 results would be passed
                phase1_results = [pset_result for pset_result in unlockeds_pset_with_face]
                phase2_results = [pset_result for pset_result in unlockeds_pset_with_face]
                
                # Calculate statistics
                stats = self.cluster_statistics.calculate_cluster_coverage_stats(
                    phase1_results=phase1_results,
                    phase2_results=phase2_results,
                    p_set_size=len(matchset) if len(matchset) > 0 else 0
                )
                
                # Save statistics to CSV
                self.cluster_statistics.save_statistics_to_csv(
                    stats=stats,
                    results_dir=self.result_logger.dir_config,
                    seed=seed,
                    cluster_count=cluster_count
                )
                
                # Print summary
                self.cluster_statistics.print_summary_statistics(stats)
                
            except Exception as e:
                print(f"Warning: Failed to calculate/save cluster statistics: {e}")

        # Create pipeline visualization showing actual images at each stage
        print(f"\nCreating pipeline visualization...")
        print(f"  Phase 2 outputs: {len(phase2_outputs)}")
        print(f"  Phase 3 outputs: {len(phase3_outputs) if phase3_outputs else 0}")
        print(f"  Evaluated faces: {len(evaluated_faces)}")
        print(f"  Padded images: {len(padded_images)}")

        self.create_pipeline_visualization(
            source_face=source_face,
            phase2_outputs=phase2_outputs,
            phase3_outputs=phase3_outputs if phase3_outputs else None,
            evaluated_faces=evaluated_faces,
            padded_images=padded_images if padded_images else None,
            target_embeddings=target_embeddings,
            phase2_embeddings=phase2_embeddings,
            phase3_embeddings=phase3_embeddings if phase3_embeddings else None,
            evaluated_embeddings=evaluated_embeddings,
            seed=seed,
            cluster_count=cluster_count
        )

        # Return lists for direct embeddings calculation
        return derived_images_list, candidate_embeddings_list 