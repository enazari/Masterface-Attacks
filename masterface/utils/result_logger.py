"""
ResultLogger for saving and managing attack results.
"""
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from skimage.metrics import structural_similarity as compare_ssim
from masterface.utils.image_utils import ImageUtils

class ResultLogger:
    """Handles logging and saving results."""

    def __init__(self, result_dir):
        """
        Initialize the result logger.

        Args:
            result_dir: Fully-formed path under which all artifacts for this
                run are written. Callers build this via
                masterface.utils.configs.build_result_dir().
        """
        self.dir_config = result_dir
        self.dir_loss_history = result_dir
        self.deriveImg_img_dir = os.path.join(result_dir, 'images')

        os.makedirs(self.dir_config, exist_ok=True)
        # images/ is created lazily in save_imgs() — Phase-1-only runs leave
        # the directory absent rather than orphaning an empty folder.

        self.results_csv_file_name = '_coverages.csv'
        self.threshold_results_csv_file_name = '_thresholds.csv'
        self.clustering_stats_csv_file_name = '_clustering_stats.csv'
        self.threshold_perfold_csv_file_name = '_thresholds_per_fold.csv'
    
    def save_thresholds(self, threshold_calculator, evaluation_method='lfw_train_test'):
        """
        Save threshold information to a CSV file.
        
        Args:
            threshold_calculator: ThresholdCalculator object
            evaluation_method: 'lfw_train_test' or 'lfw_10fold'
        """
        if evaluation_method == 'lfw_10fold':
            self._save_thresholds_10fold(threshold_calculator)
            # Also save per-fold statistics
            self._save_thresholds_per_fold(threshold_calculator)
        else:
            self._save_thresholds_train_test(threshold_calculator)
    
    # Paper terminology shared across both eval modes and both CSVs.
    _THRESHOLD_ROWS = [
        ('FAR@0.001 from below (τ↓)', 'far001_from_below'),
        ('FAR@0.001 from above (τ↑)', 'far001_from_above'),
        ('Best accuracy',             'best_acc'),
    ]

    def _save_thresholds_10fold(self, threshold_calculator):
        """Write the three thresholds (10-fold averaged) to _thresholds.csv."""
        cols = [
            'name',
            'threshold (averaged over 10 folds)',
            'average accuracy',
            'false acceptance rate (averaged)',
            'false rejection rate (averaged)',
        ]
        rows = []
        for label, key in self._THRESHOLD_ROWS:
            t = getattr(threshold_calculator, f'avg_threshold_{key}')
            if t is None:
                continue
            rows.append([
                label,
                t,
                getattr(threshold_calculator, f'avg_accuracy_{key}'),
                getattr(threshold_calculator, f'avg_far_{key}'),
                getattr(threshold_calculator, f'avg_frr_{key}'),
            ])

        file_path = self.dir_config + '/' + self.threshold_results_csv_file_name
        file_exists = os.path.exists(file_path)
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(cols)
            for row in rows:
                writer.writerow(row)
    
    def _save_thresholds_train_test(self, threshold_calculator):
        """Write the three thresholds (train/test split) to _thresholds.csv."""
        cols = [
            'name',
            'threshold (from LFW train)',
            'LFW train accuracy',
            'LFW test accuracy',
            'false acceptance rate',
            'false rejection rate',
        ]
        rows = []
        for label, key in self._THRESHOLD_ROWS:
            t = getattr(threshold_calculator, f'threshold_{key}')
            if t is None:
                continue
            idx = threshold_calculator.thresh_stack.index(t)
            test_acc = threshold_calculator.test_acc_stack[idx]
            if test_acc is None:
                test_acc = 'N/A'
            rows.append([
                label,
                threshold_calculator.thresh_stack[idx],
                threshold_calculator.acc_stack[idx],
                test_acc,
                threshold_calculator.far_stack[idx],
                threshold_calculator.frr_stack[idx],
            ])

        file_path = self.dir_config + '/' + self.threshold_results_csv_file_name
        file_exists = os.path.exists(file_path)
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(cols)
            for row in rows:
                writer.writerow(row)
    
    def _save_thresholds_per_fold(self, threshold_calculator):
        """
        Save per-fold threshold statistics for 10-fold cross-validation.
        
        Includes per-fold values, mean, median, and standard deviation for each metric.
        
        Args:
            threshold_calculator: ThresholdCalculator object with fold_results
        """
        if not hasattr(threshold_calculator, 'fold_results') or \
           threshold_calculator.fold_results is None or \
           len(threshold_calculator.fold_results) == 0:
            print("  ⚠️  Warning: No per-fold results available to save")
            return
        
        fold_results = threshold_calculator.fold_results
        num_folds = len(fold_results)
        
        # Prepare data structure for all threshold types (paper terminology).
        threshold_types = [
            ('far001_from_below', 'FAR@0.001 from below (τ↓)'),
            ('far001_from_above', 'FAR@0.001 from above (τ↑)'),
            ('best_acc',          'Best Accuracy'),
        ]
        
        # Build CSV content
        file_path = os.path.join(self.dir_config, self.threshold_perfold_csv_file_name)
        
        with open(file_path, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            
            # Header
            writer.writerow(['10-Fold Cross-Validation: Per-Fold Statistics'])
            writer.writerow([])
            
            # For each threshold type
            for threshold_key, threshold_name in threshold_types:
                writer.writerow([f'=== {threshold_name} ==='])
                writer.writerow([])
                
                # Extract per-fold values
                thresholds = []
                accuracies = []
                fars = []
                frrs = []
                
                for fold in fold_results:
                    thresh = fold.get(f'threshold_{threshold_key}')
                    acc = fold.get(f'accuracy_{threshold_key}')
                    far = fold.get(f'far_{threshold_key}')
                    frr = fold.get(f'frr_{threshold_key}')
                    
                    # Skip if not available
                    if thresh is None:
                        continue
                    
                    thresholds.append(thresh)
                    accuracies.append(acc)
                    fars.append(far)
                    frrs.append(frr)
                
                if not thresholds:
                    writer.writerow(['No data available for this threshold type'])
                    writer.writerow([])
                    continue
                
                # Per-fold values
                writer.writerow(['Fold', 'Threshold', 'Accuracy', 'FAR', 'FRR'])
                for i in range(len(thresholds)):
                    writer.writerow([
                        f'Fold {i+1}',
                        f'{thresholds[i]:.6f}',
                        f'{accuracies[i]:.6f}',
                        f'{fars[i]:.6f}',
                        f'{frrs[i]:.6f}'
                    ])
                
                writer.writerow([])
                
                # Summary statistics
                writer.writerow(['Statistic', 'Threshold', 'Accuracy', 'FAR', 'FRR'])
                writer.writerow([
                    'Mean',
                    f'{np.mean(thresholds):.6f}',
                    f'{np.mean(accuracies):.6f}',
                    f'{np.mean(fars):.6f}',
                    f'{np.mean(frrs):.6f}'
                ])
                writer.writerow([
                    'Median',
                    f'{np.median(thresholds):.6f}',
                    f'{np.median(accuracies):.6f}',
                    f'{np.median(fars):.6f}',
                    f'{np.median(frrs):.6f}'
                ])
                writer.writerow([
                    'Std Dev',
                    f'{np.std(thresholds):.6f}',
                    f'{np.std(accuracies):.6f}',
                    f'{np.std(fars):.6f}',
                    f'{np.std(frrs):.6f}'
                ])
                writer.writerow([
                    'Min',
                    f'{np.min(thresholds):.6f}',
                    f'{np.min(accuracies):.6f}',
                    f'{np.min(fars):.6f}',
                    f'{np.min(frrs):.6f}'
                ])
                writer.writerow([
                    'Max',
                    f'{np.max(thresholds):.6f}',
                    f'{np.max(accuracies):.6f}',
                    f'{np.max(fars):.6f}',
                    f'{np.max(frrs):.6f}'
                ])
                
                writer.writerow([])
                writer.writerow([])
        
        print(f"  ✓ Per-fold statistics saved to: {file_path}")
    
    def GA_loss_report(self, my_cluster, number, my_sum_from_p, my_not_crackeds_of_p,
                       my_sum_from_n, my_not_crackeds_of_n, pop_size):
        """
        Record genetic algorithm loss information to a CSV file.
        
        Args:
            my_cluster: Cluster index
            number: Generation number
            my_sum_from_p: Sum of distances from P-set
            my_not_crackeds_of_p: Number of not cracked locks in P-set
            my_sum_from_n: Sum of distances from N-set
            my_not_crackeds_of_n: Number of not cracked locks in N-set
            pop_size: Population size
        """
        cols = [
            'cluster',
            'number',
            'sum of distances from p-set',
            'number of NOT cracked locks in p-set',
            'sum of distances from n-set',
            'number of NOT cracked locks in n-set',
            'population size'
        ]
        row = [
            str(my_cluster + 1),
            number,
            my_sum_from_p,
            my_not_crackeds_of_p,
            my_sum_from_n,
            my_not_crackeds_of_n,
            pop_size
        ]

        file_path = self.dir_config + '/phase1_loss.csv'
        file_exists = os.path.exists(file_path)
        
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            
            if not file_exists:
                writer.writerow(cols)
                
            writer.writerow(row)
    
    def loss_log(self, iter, loss, file_name):
        """
        Log loss values to a CSV file.
        
        Args:
            iter: Iteration number
            loss: Loss value
            file_name: Name of the CSV file
        """
        with open(f"{self.dir_loss_history}/{file_name}", 'a') as f_object:
            writer_object = csv.writer(f_object)
            writer_object.writerow([iter, loss])
    
    def save_clustering_stats(self, seed, algorithm, num_clusters_requested, clustering_stats):
        """
        Save clustering statistics to a CSV file.
        
        Args:
            seed: Random seed used
            algorithm: Clustering algorithm used (kmeans/spherical_kmeans/kmedoids/spherical_kmedoids)
            num_clusters_requested: Number of clusters requested in config
            clustering_stats: Dict with keys 'num_noise_points', 'cluster_sizes', 'algorithm_used', 'num_clusters_detected'
        """
        file_path = os.path.join(self.dir_config, self.clustering_stats_csv_file_name)
        file_exists = os.path.exists(file_path)
        
        num_noise_points = clustering_stats.get('num_noise_points', 0)
        cluster_sizes = clustering_stats.get('cluster_sizes', [])
        num_clusters_detected = clustering_stats.get('num_clusters_detected', len(cluster_sizes))
        
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            
            # Write header if file doesn't exist
            if not file_exists:
                writer.writerow(['seed', 'algorithm', 'num_clusters_requested', 'num_clusters_detected', 
                               'cluster_id', 'cluster_size', 'num_noise_points'])
            
            # Write one row per cluster
            for cluster_id, cluster_size in enumerate(cluster_sizes):
                writer.writerow([
                    str(seed),
                    algorithm,
                    str(num_clusters_requested),
                    str(num_clusters_detected),
                    str(cluster_id),
                    str(cluster_size),
                    str(num_noise_points)
                ])
    
    def save_to_csv_local(self, pset_metrics=None,
                          clstr_index=None, clstr_count=None, method_name=None, seed=None, ssim=None,
                          unseen_metrics=None, source_face_dist=None, embedding_drift_dist=None,
                          # Legacy parameters for backward compatibility
                          pset_unlockeds=None, pset_avg_of_dists=None, pset_count_of_unlockeds=None,
                          nset_unlockeds=None, nset_avg_of_dists=None, nset_count_of_unlockeds=None,
                          cfp_unseen_unlockeds=None, cfp_unseen_avg_of_dists=-1, cfp_unseen_count_of_locks=0,
                          unseen_datasets_results=None,
                          unseen_unlockeds=None, unseen_avg_of_dists=-1, unseen_count_of_locks=0, unseen_size=0):
        """
        Save local coverage results to a CSV file with identity-level metrics.
        
        New signature (preferred):
            pset_metrics: Dict with identity-level metrics for matchset
            unseen_metrics: Dict with identity-level metrics for unseen matchset
            clstr_index, clstr_count, method_name, seed, ssim: Standard params
        
        Legacy signature (for backward compatibility):
            Uses old individual parameters (pset_unlockeds, pset_avg_of_dists, etc.)
        """
        # Check if using new metrics format
        if pset_metrics is not None:
            # New format with identity-level metrics
            self._save_with_identity_metrics(
                pset_metrics, clstr_index, clstr_count,
                method_name, seed, ssim, unseen_metrics, source_face_dist,
                embedding_drift_dist
            )
        else:
            # Legacy format - convert to metrics dicts
            pset_unlockeds_percent = self.local_coverage_calc_helper(pset_unlockeds)
            
            pset_metrics = {
                'covered_instances': pset_count_of_unlockeds,
                'covered_instances_pct': pset_unlockeds_percent,
                'avg_distance': pset_avg_of_dists
            }
            
            # Handle legacy unseen parameters
            if unseen_unlockeds is not None:
                unseen_percent = self.local_coverage_calc_helper(unseen_unlockeds) if unseen_unlockeds else 0
                unseen_metrics = {
                    'covered_instances': unseen_count_of_locks,
                    'covered_instances_pct': unseen_percent,
                    'avg_distance': unseen_avg_of_dists
                }
            elif unseen_datasets_results or cfp_unseen_unlockeds:
                # Old per-dataset format - not supported with new metrics
                # Fall back to legacy CSV format
                self._save_legacy_format(
                    pset_unlockeds, pset_avg_of_dists, pset_count_of_unlockeds,
                    nset_unlockeds, nset_avg_of_dists, nset_count_of_unlockeds,
                    clstr_index, clstr_count, method_name, seed, ssim,
                    cfp_unseen_unlockeds, cfp_unseen_avg_of_dists, cfp_unseen_count_of_locks,
                    unseen_datasets_results
                )
                return
            
            # Save with minimal metrics (no identity-level data)
            self._save_with_identity_metrics(
                pset_metrics, clstr_index, clstr_count,
                method_name, seed, ssim, unseen_metrics, source_face_dist,
                embedding_drift_dist
            )
    
    def _save_with_identity_metrics(self, pset_metrics, clstr_index,
                                     clstr_count, method_name, seed, ssim, unseen_metrics=None, source_face_dist=None, embedding_drift_dist=None):
        """Save results with full identity-level metrics."""
        # Build column headers
        cols = [
            'phase', 'cluster', 'of_clusters',
            # Matchset metrics
            'matchset_total_identities',
            'matchset_coverage_%',
            'matchset_covered_instances',
            'matchset_avg_dist',
        ]
        
        # Build row data
        # Special handling for cluster_index:
        # -1 = Accumulative row -> "Accumulative"
        # -2 = Source-Face row -> "Source-Face"
        # >= 0 = Regular cluster -> cluster number (1-indexed)
        if clstr_index == -2:
            cluster_display = "Source-Face"
        elif clstr_index == -1:
            cluster_display = "Accumulative"
        else:
            cluster_display = str(clstr_index + 1)
        
        row = [
            method_name,
            cluster_display,
            str(clstr_count),
            # Matchset
            str(pset_metrics.get('total_identities', 0)),
            str(pset_metrics.get('covered_instances_pct', 0.0)),
            str(pset_metrics.get('covered_instances', 0)),
            str(pset_metrics.get('avg_distance', -1.0)),
        ]
        
        # Add unseen matchset columns if provided
        if unseen_metrics is not None:
            cols.extend([
                'unseen_matchset_total_identities',
                'unseen_matchset_coverage_%',
                'unseen_matchset_covered_instances',
                'unseen_matchset_avg_dist',
            ])
            row.extend([
                str(unseen_metrics.get('total_identities', 0)),
                str(unseen_metrics.get('covered_instances_pct', 0.0)),
                str(unseen_metrics.get('covered_instances', 0)),
                str(unseen_metrics.get('avg_distance', -1.0)),
            ])
        
        # Add seed, ssim, embedding_drift_dist, and source_face_dist
        cols.extend(['seed', 'ssim', 'embedding_drift_dist', 'source_face_dist'])
        row.extend([
            str(seed), 
            str(ssim), 
            str(embedding_drift_dist if embedding_drift_dist is not None else -1.0),
            str(source_face_dist if source_face_dist is not None else -1.0)
        ])
        
        # Write to CSV
        file_path = self.dir_config + '/' + self.results_csv_file_name
        file_exists = os.path.exists(file_path)
        
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(cols)
            writer.writerow(row)
    
    def _save_legacy_format(self, pset_unlockeds, pset_avg_of_dists, pset_count_of_unlockeds,
                           nset_unlockeds, nset_avg_of_dists, nset_count_of_unlockeds,
                           clstr_index, clstr_count, method_name, seed, ssim,
                           cfp_unseen_unlockeds, cfp_unseen_avg_of_dists, cfp_unseen_count_of_locks,
                           unseen_datasets_results):
        """Legacy format for per-dataset unseen results (backward compatibility only)."""
        pset_unlockeds_percent = self.local_coverage_calc_helper(pset_unlockeds)
        
        if unseen_datasets_results is None:
            unseen_datasets_results = {}
            if cfp_unseen_unlockeds is not None:
                unseen_datasets_results['cfp'] = (
                    cfp_unseen_unlockeds,
                    cfp_unseen_avg_of_dists,
                    cfp_unseen_count_of_locks,
                    len(cfp_unseen_unlockeds)
                )
        
        cols = [
            'phase', 'cluster', 'of_clusters',
            'matchset_coverage_%', 'matchset_covered', 'matchset_avg_dist',
            'seed', 'ssim'
        ]
        
        row = [
            method_name, str(clstr_index + 1), str(clstr_count),
            pset_unlockeds_percent, str(pset_count_of_unlockeds), str(pset_avg_of_dists),
            str(seed), str(ssim)
        ]
        
        # Add per-dataset unseen columns
        for dataset_name in sorted(unseen_datasets_results.keys()):
            unlockeds, avg_dists, count_locks, dataset_size = unseen_datasets_results[dataset_name]
            unseen_percent = self.local_coverage_calc_helper(unlockeds)
            cols.extend([
                f'{dataset_name}_unseen_total_size', f'{dataset_name}_unseen_coverage_%',
                f'{dataset_name}_unseen_covered', f'{dataset_name}_unseen_avg_dist'
            ])
            row.extend([str(dataset_size), unseen_percent, str(count_locks), str(avg_dists)])
        
        file_path = self.dir_config + '/' + self.results_csv_file_name
        file_exists = os.path.exists(file_path)
        
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            if not file_exists:
                writer.writerow(cols)
            writer.writerow(row)
    
    def save_to_csv_global(self, pset_unlockeds,
                          method_name, clstr_count, seed, cfp_unlockeds=None, unseen_unlockeds=None, unseen_size=0):
        """
        Save global/accumulative coverage results to a CSV file.
        
        Args:
            pset_unlockeds: 2D array of unlocked statuses for P-set
            method_name: Name of the method
            clstr_count: Number of clusters
            seed: Random seed
            cfp_unlockeds: (deprecated) Use unseen_unlockeds
            unseen_unlockeds: 2D array of unlocked statuses for unseen matchset
            unseen_size: Total size of unseen matchset
        """
        # Calculate percentages
        pset_unlockeds_percent = self.accumulative_coverage_calc_helper(pset_unlockeds)
        
        # Calculate unique counts for accumulation row
        pset_unlockeds_array = np.array(pset_unlockeds)
        pset_accumulation = np.any(pset_unlockeds_array, axis=0)
        pset_unique_count = np.count_nonzero(pset_accumulation)
        
        # Use new unseen_unlockeds if provided, otherwise fall back to cfp_unlockeds
        if unseen_unlockeds is None and cfp_unlockeds is not None and len(cfp_unlockeds) > 0:
            unseen_unlockeds = cfp_unlockeds
            unseen_size = len(cfp_unlockeds[0]) if len(cfp_unlockeds) > 0 else 0

        if unseen_unlockeds is not None and len(unseen_unlockeds) > 0:
            unseen_unlockeds_percent = self.accumulative_coverage_calc_helper(unseen_unlockeds)
            unseen_unlockeds_array = np.array(unseen_unlockeds)
            unseen_accumulation = np.any(unseen_unlockeds_array, axis=0)
            unseen_unique_count = np.count_nonzero(unseen_accumulation)
            
            row = [
                method_name,
                'accumulation',
                str(clstr_count),
                '-',  # matchset_total_identities (not applicable for accumulation)
                pset_unlockeds_percent,  # matchset_coverage_%
                str(pset_unique_count),  # matchset_covered_instances
                '-',  # matchset_avg_dist
                '-',  # unseen_matchset_total_identities (not applicable for accumulation)
                unseen_unlockeds_percent,  # unseen_matchset_coverage_%
                str(unseen_unique_count),  # unseen_matchset_covered_instances
                '-',  # unseen_matchset_avg_dist
                str(seed),
                '-',  # ssim
                '-',  # embedding_drift_dist
                '-'   # source_face_dist
            ]
            
            print(f"\n{method_name} - Accumulated Results:")
            print(f"  Matchset: {pset_unique_count} unique images covered ({pset_unlockeds_percent}%)")
            print(f"  Unseen matchset: {unseen_unique_count} unique images covered ({unseen_unlockeds_percent}%)")
        else:
            # No unseen matchset - legacy format
            row = [
                method_name,
                'accumulation',
                str(clstr_count),
                '-',  # matchset_total_identities (not applicable for accumulation)
                pset_unlockeds_percent,  # matchset_coverage_%
                str(pset_unique_count),  # matchset_covered_instances
                '-',  # matchset_avg_dist
                str(seed),
                '-',  # ssim
                '-',  # embedding_drift_dist
                '-'   # source_face_dist
            ]
            
            print(f"\n{method_name} - Accumulated Results:")
            print(f"  Matchset: {pset_unique_count} unique images covered ({pset_unlockeds_percent}%)")

        file_path = self.dir_config + '/' + self.results_csv_file_name
        with open(file_path, 'a') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(row)
    
    def local_coverage_calc_helper(self, unlockeds):
        """
        Calculate local coverage percentage.
        
        Args:
            unlockeds: List of unlocked statuses (1 or 0)
            
        Returns:
            Percentage of unlocked faces
        """
        count = len(unlockeds)
        if count == 0:
            return 0
            
        local_coverage = sum(unlockeds) / count
        local_coverage = round(100 * local_coverage, 3)
        
        return local_coverage

    def accumulative_coverage_calc_helper(self, unlockeds):
        """
        Calculate accumulative coverage percentage.
        
        Args:
            unlockeds: 2D array of unlocked statuses
            
        Returns:
            Percentage of faces unlocked by any embedding
        """
        unlockeds = np.array(unlockeds)
        if unlockeds.shape[-1] == 0:
            return 0

        # A face is considered unlocked if any embedding unlocks it
        accumulation = np.any(unlockeds, axis=0)
        global_coverage = round(np.count_nonzero(accumulation) * 100 / accumulation.shape[0], 3)
        
        return global_coverage
    
    def save_imgs(self, cluster_index, method_name, generator_input,
                  cluster_count, seed,
                 img_size, img_unnormalizer_function, source_face):
        """
        Save generated images and calculate SSIM.
        
        Args:
            cluster_index: Index of the cluster
            method_name: Name of the method
            generator_input: Generated image
            cluster_count: Number of clusters
            seed: Random seed
            img_size: Size of the image
            img_unnormalizer_function: Function to unnormalize images
            source_face: Base face for deriveImg
            
        Returns:
            SSIM value
        """
        gen_imgs = generator_input

        # Unnormalize and clip images
        gen_imgs = img_unnormalizer_function(gen_imgs)
        gen_imgs = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(gen_imgs)

        # Prepare images for SSIM calculation
        imageB = gen_imgs
        imageA = ImageUtils.clip_to_0_255_and_change_dtype_to_uint8(
            img_unnormalizer_function(source_face).reshape(img_size, img_size, 3)
        )
        
        # Compute SSIM for each channel independently
        ssim_r = compare_ssim(imageA[:, :, 0], imageB[:, :, 0])
        ssim_g = compare_ssim(imageA[:, :, 1], imageB[:, :, 1])
        ssim_b = compare_ssim(imageA[:, :, 2], imageB[:, :, 2])

        # Combine the SSIM measures
        ssim = (ssim_r + ssim_g + ssim_b) / 3
        print(f"SSIM value of Attacked Source Face image: {ssim}")

        # Display and save the image
        plt.imshow(gen_imgs)
        plt.axis('off')  # Remove axis ticks and labels

        os.makedirs(self.deriveImg_img_dir, exist_ok=True)
        dir_ = f"{self.deriveImg_img_dir}/{method_name}{cluster_count}_clstrs_{seed}seed"

        if not os.path.exists(dir_):
            os.makedirs(dir_)
            
        plt.savefig(f"{dir_}/cluster_%06d.png" % cluster_index, bbox_inches='tight', pad_inches=0)
        plt.close()
        
        return ssim 