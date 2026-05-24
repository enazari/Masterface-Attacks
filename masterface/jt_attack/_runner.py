"""
J-Attack Scaling Experiment Script

Runs scaling experiments to measure how masterface coverage varies with
the number of identities in the matchset.
"""

# Standard library imports
import os
import sys
import logging
import yaml
import warnings
import argparse
import time
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from masterface.utils.configs import find_config, build_result_dir

# Configure TensorFlow environment BEFORE any other imports.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_CPP_MIN_VLOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION'] = 'python'
# retina-face (0.0.17) was written for Keras 2; under TF 2.16+/Keras 3 it
# applies raw TF ops to KerasTensors during model build, which Keras 3
# rejects. Route TF to the tf_keras compatibility package instead.
os.environ['TF_USE_LEGACY_KERAS'] = '1'
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)

# Suppress Python-level warnings
warnings.filterwarnings('ignore')

# Context manager to suppress stderr
class SuppressStderr:
    def __enter__(self):
        self.old_stderr_fd = os.dup(2)
        self.devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.devnull, 2)
        return self
    
    def __exit__(self, *args):
        os.dup2(self.old_stderr_fd, 2)
        os.close(self.old_stderr_fd)
        os.close(self.devnull)

# PyTorch setup
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

import importlib.util
import numpy as np
from PIL import Image

# Local imports
from masterface.jt_attack import JAttackRunner, JAttackLogger, JAttackPlotter
from masterface.utils.result_logger import ResultLogger
from masterface.utils.distance_functions import DistanceFunctions
from masterface.utils.face_mapper_wrapper import FaceMapperWrapper
from masterface.data.data_manager import DataManager
from masterface.metrics.threshold import ThresholdCalculator


def load_configuration(config_name):
    """Load configuration from YAML file."""
    config_path = find_config(config_name)
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file {config_path} not found.")
    except yaml.YAMLError as e:
        raise ValueError(f"Configuration file {config_path} is not valid YAML: {e}")


def add_missing_config_defaults(config):
    """Add default values for parameters not specified in j_attack config."""
    defaults = {
        # Unseen matchset (not used in j_attack)
        'unseen_matchset': {
            'lfw': {'number_of_identities': 0, 'detector': config.get('detector', 'retinaface'), 'instances_per_identity': -1},
            'cfp': {'number_of_identities': 0, 'detector': config.get('detector', 'retinaface'), 'instances_per_identity': -1, 'directory': 'image_datasets/cfp-dataset/Data/Images'},
            'casia-webface': {'number_of_identities': 0, 'detector': None, 'instances_per_identity': -1, 'directory': 'image_datasets/webface_112x112'}
        },
        # Source face (not used in j_attack, but required by some components)
        'source_face': 'data/source_faces/default.jpg',
        # Image derivation (not used in j_attack)
        'deriveImg_loss_function': 'euclidean',
        'deriveImg_iterations': 1000,
        'deriveImg_perturbation_limit': 0.3,
        # Thresholds
        'match_set_threshold_coefficient': 1.0,
        # Clustering (not used in j_attack)
        'clustering_algorithm': 'kmeans',
        'match_set_number_of_clusters_list': [1],
        # Flip test
        'flip_test_for_masterface': False,
        # J-Attack clustering experiment
        'final_k': 1,  # Maximum number of clusters to test (1 = single cluster only, backward compatible)
    }
    
    for key, value in defaults.items():
        if key not in config:
            config[key] = value
    
    return config


def load_face_mapper_model(model_name):
    """Load a face mapper class from the model registry."""
    from masterface.models import get_model_class
    try:
        descriptor_class = get_model_class(model_name)
        face_mapper = descriptor_class.get_model(device='cpu')
        face_mapper.descriptor_class = descriptor_class
        face_mapper_unnormalizer = descriptor_class.undo_preprocessing
        face_mapper_normalizer = descriptor_class.perform_preprocessing
        model_input_size = descriptor_class.get_input_size()
        return face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size
    
    except Exception as e:
        print(f"Error loading model {model_name}: {str(e)}")
        raise


def save_configuration(result_dir, config):
    """Save the full configuration to a YAML file at the experiment root."""
    config_path = os.path.join(result_dir, 'config.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, indent=2)
    print(f"Configuration saved to: {config_path}")


VALID_THRESHOLD_TYPES = ('far001_from_below', 'far001_from_above', 'best_acc')


def _resolve_threshold(threshold_calculator, config, evaluation_method):
    """Return the base threshold selected by config['use_threshold_type']."""
    name = config.get('use_threshold_type', 'far001_from_below')
    if name not in VALID_THRESHOLD_TYPES:
        raise ValueError(
            f"Unknown use_threshold_type '{name}'. "
            f"Valid options: {VALID_THRESHOLD_TYPES}"
        )
    prefix = 'avg_threshold_' if evaluation_method == 'lfw_10fold' else 'threshold_'
    value = getattr(threshold_calculator, f'{prefix}{name}')
    if value is None:
        raise ValueError(
            f"Threshold '{name}' not available for this configuration "
            f"(no candidate FAR satisfied the direction constraint)."
        )
    return value


def initialize_components(config, face_mapper, face_mapper_normalizer, model_input_size,
                         result_dir, device):
    """Initialize all required components for j_attack."""

    # Reuse the same result_dir for the optimizer-progress logger so we don't
    # spawn a second, mostly-empty timestamped folder alongside the j_attack one.
    result_logger = ResultLogger(result_dir=result_dir)
    
    # Wrap face mapper
    face_mapper_wrapper = FaceMapperWrapper(face_mapper)
    
    # Initialize DataManager
    data_manager = DataManager(
        img_size=model_input_size,
        img_normalizer_function=face_mapper_normalizer,
        model_name=config['model_name'],
        face_mapper_wrapper=face_mapper_wrapper,
        device=device,
        detector=config.get('detector', 'retinaface'),
        lfw_funneled=config.get('lfw_funneled', True),
        use_lmdb=config.get('use_lmdb', False),
        flip_test=config.get('flip_test', False)
    )
    
    # Load datasets based on matchset configuration
    matchset_config = config.get('matchset', {})
    if matchset_config.get('cfp', {}).get('number_of_identities', 0) != 0:
        cfp_dir = matchset_config['cfp'].get('directory', 'image_datasets/cfp-dataset/Data/Images')
        cfp_detector = matchset_config['cfp'].get('detector', config.get('detector', 'retinaface'))
        data_manager.load_cfp_dataset(cfp_dir, cfp_detector)
    
    if matchset_config.get('casia-webface', {}).get('number_of_identities', 0) != 0:
        casia_dir = matchset_config['casia-webface'].get('directory', 'image_datasets/webface_112x112')
        casia_detector = matchset_config['casia-webface'].get('detector', None)
        data_manager.load_casia_webface_dataset(casia_dir, casia_detector)
    
    # Get distance function
    distance_func = DistanceFunctions.get_distance_function(config['distance_func'])
    
    # Load 10-fold data if needed for threshold evaluation
    evaluation_method = config.get('threshold_evaluation_method', 'lfw_10fold')
    if evaluation_method == 'lfw_10fold':
        print("\nLoading 10-fold cross-validation data...")
        data_manager.load_10fold_data()
    
    # Calculate or load threshold using the cache system
    print("\nCalculating/loading threshold...")
    
    from masterface.data.threshold_cache import ThresholdCache
    
    # Build cache key
    cache_path = ThresholdCache.get_cache_path(
        model_name=config['model_name'],
        detector=config.get('detector', 'retinaface'),
        distance_func=config['distance_func'],
        evaluation_method=evaluation_method,
        flip_test=config.get('flip_test', False),
        funneled=config.get('lfw_funneled', True)
    )
    
    # Try to load from cache
    if ThresholdCache.exists_and_valid(cache_path, evaluation_method):
        threshold_calculator = ThresholdCache.load_into_calculator(
            cache_path=cache_path,
            X_train=data_manager.X_train,
            distance_func=distance_func,
            X_test=data_manager.X_test if evaluation_method == 'lfw_train_test' else None,
            X_10fold=data_manager.X_10fold if evaluation_method == 'lfw_10fold' else None,
            fold_sizes=data_manager.fold_sizes_10fold if evaluation_method == 'lfw_10fold' else None
        )
    else:
        threshold_calculator = None
    
    if threshold_calculator is not None:
        print(f"✓ Loaded cached thresholds from: {cache_path}")
    else:
        print("Cache miss - calculating thresholds...")
        if evaluation_method == 'lfw_10fold':
            print("Evaluating thresholds using 10-fold cross-validation...")
            threshold_calculator = ThresholdCalculator(
                X_train=data_manager.X_train,
                distance_func=distance_func,
                X_10fold=data_manager.X_10fold,
                fold_sizes=data_manager.fold_sizes_10fold
            )
            threshold_calculator.evaluate_10fold(data_manager.labels_10fold)
        else:
            print("Evaluating thresholds using train/test split...")
            threshold_calculator = ThresholdCalculator(
                X_train=data_manager.X_train,
                distance_func=distance_func,
                X_test=data_manager.X_test
            )
            threshold_calculator.obtain_threshold()
            threshold_calculator.calc_metrics_in_a_stack()
            threshold_calculator.obtain_best_001_far()
        ThresholdCache.save_from_calculator(cache_path, threshold_calculator, evaluation_method)
        print(f"✓ Cached thresholds to: {cache_path}")

    matchset_threshold = (
        _resolve_threshold(threshold_calculator, config, evaluation_method)
        * config.get('match_set_threshold_coefficient', 1.0)
    )
    print(f"Matchset threshold: {matchset_threshold:.4f}")
    
    return data_manager, result_logger, distance_func, matchset_threshold


def run_single_j_attack_task_worker(num_identities, seed, embeddings_source, labels, 
                                    instances_per_identity, config, matchset_threshold, 
                                    distance_func_name, final_k):
    """
    Lightweight worker function for parallel j-attack execution with clustering.
    
    Receives pre-computed embeddings instead of reloading model/data.
    This function runs in a separate process and must be picklable.
    
    Args:
        num_identities: Number of identities to select
        seed: Random seed for this iteration
        embeddings_source: Pre-computed embeddings array
        labels: Labels for the embeddings
        instances_per_identity: Instances per identity constraint (-1 for all)
        config: Configuration dictionary
        matchset_threshold: Threshold for coverage calculation
        distance_func_name: Name of distance function ('euclidean' or 'cosine')
        final_k: Maximum number of clusters to test (1 to final_k)
        
    Returns:
        dict: Results with best_coverage_percentage, all_k_results (list of dicts per k)
    """
    # Suppress output in worker processes
    import os
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    import warnings
    warnings.filterwarnings('ignore')
    
    import random
    import numpy as np
    from masterface.utils.distance_functions import DistanceFunctions
    from masterface.optimization.factory import OptimizerManager
    from masterface.metrics.coverage import CoverageCalculator
    from masterface.data.cluster_manager import ClusterManager
    
    # Set random seeds
    random.seed(seed)
    np.random.seed(seed)
    
    # Get distance function
    distance_func = DistanceFunctions.get_distance_function(distance_func_name)
    
    # Select identities (copied from JAttackRunner logic)
    unique_labels = np.unique(labels)
    label_to_indices = {label: np.where(labels == label)[0] for label in unique_labels}
    
    # Filter labels by instances_per_identity constraint if needed
    if instances_per_identity > 0:
        valid_labels = [label for label in unique_labels 
                       if len(label_to_indices[label]) >= instances_per_identity]
    else:
        valid_labels = list(unique_labels)
    
    if len(valid_labels) < num_identities:
        raise ValueError(f"Not enough identities with constraint instances_per_identity={instances_per_identity}")
    
    # Randomly select identities
    np.random.seed(seed)
    selected_labels = np.random.choice(valid_labels, size=num_identities, replace=False)
    
    # Extract embeddings for selected identities
    matchset_embeddings = []
    for label in selected_labels:
        indices = label_to_indices[label]
        if instances_per_identity == -1:
            num_instances = len(indices)
        else:
            num_instances = min(instances_per_identity, len(indices))
        
        for idx in range(num_instances):
            chosen_index = indices[idx]
            embedding = embeddings_source[chosen_index]
            if len(embedding.shape) > 1:
                embedding = embedding.squeeze()
            matchset_embeddings.append(embedding)
    
    matchset_embeddings = np.array(matchset_embeddings)
    total_matchset_size = len(matchset_embeddings)
    
    # Prepare for k-loop
    all_k_results = []
    best_coverage = -1
    best_results = None
    
    # Loop through k values
    for k in range(1, final_k + 1):
        # Skip k values larger than the number of embeddings
        if k > total_matchset_size:
            continue
        
        # For k=1, use single cluster approach
        if k == 1:
            clusters_to_optimize = [matchset_embeddings]
        else:
            # For k>1, perform spherical k-means clustering
            matchset_clusters, clustering_stats = ClusterManager.return_clusters(
                matchset=matchset_embeddings,
                matchset_number_of_clusters=k,
                algorithm='spherical_kmeans'
            )
            clusters_to_optimize = matchset_clusters
        
        # Optimize each cluster and track best
        k_best_coverage = -1
        k_best_embedding = None
        k_best_cluster_id = -1
        k_best_cluster_size = -1
        
        for cluster_idx, cluster_embeddings in enumerate(clusters_to_optimize):
            # Run optimization on this cluster
            embedding_dim = cluster_embeddings.shape[-1]
    
            GA_number_of_generations = config.get('GA_number_of_generations', 100)
            GA_sigma = 0.3
            GA_population_size = config.get('GA_population_size', 50)
            matchset_data_lock_weight = config.get('match_set_distance_lock_balance', 1.0)
            
            optimizer_manager = OptimizerManager(
                optimizer_type='ga'
            )
            
            optimizer = optimizer_manager.initialize_optimizer(
                matchset_cluster=cluster_embeddings,
                matchset_data_lock_weight=matchset_data_lock_weight,
                matchset_threshold=matchset_threshold,
                distance_func=distance_func,
                GA_number_of_generations=GA_number_of_generations,
                GA_sigma=GA_sigma,
                GA_population_size=GA_population_size
            )
    
            if GA_number_of_generations > 0:
                # Run GA optimizer without result logging (to avoid creating result directories)
                for gen in range(GA_number_of_generations):
                    optimizer.step()
                cluster_best_embedding = optimizer.best_ind  # Lmmaes uses .best_ind attribute
            else:
                cluster_best_embedding = np.mean(cluster_embeddings, axis=0)
                cluster_best_embedding = cluster_best_embedding / np.linalg.norm(cluster_best_embedding)
            
            # Calculate coverage on FULL matchset (not just cluster)
            coverage_calculator = CoverageCalculator(
                distance_func=distance_func,
                thresh_in_use=matchset_threshold
            )
            
            opened, avg_distance, num_covered = coverage_calculator.master_tester(
                potential_master_embedding=cluster_best_embedding,
                data=matchset_embeddings
            )
            
            cluster_coverage_pct = (num_covered / total_matchset_size * 100.0) if total_matchset_size > 0 else 0.0
            
            # Track best for this k value
            if cluster_coverage_pct > k_best_coverage:
                k_best_coverage = cluster_coverage_pct
                k_best_embedding = cluster_best_embedding
                k_best_cluster_id = cluster_idx + 1  # 1-indexed
                k_best_cluster_size = len(cluster_embeddings)
        
        # Record result for this k
        k_result = {
            'num_clusters': k,
            'coverage_percentage': k_best_coverage,
            'num_covered': int(k_best_coverage * total_matchset_size / 100.0),
            'total_matchset_size': total_matchset_size,
            'best_cluster_id': k_best_cluster_id,
            'best_cluster_size': k_best_cluster_size
        }
        all_k_results.append(k_result)
        
        # Track overall best
        if k_best_coverage > best_coverage:
            best_coverage = k_best_coverage
            best_results = k_result
    
    return {
        'best_results': best_results,
        'all_k_results': all_k_results
    }


def run_j_attack_experiment(config, data_manager, result_logger, distance_func, 
                           matchset_threshold, result_dir):
    """Run the J-Attack scaling experiment."""
    
    # Extract j_attack parameters
    min_identities = config.get('j_attack_min_identities', 2)
    max_identities = config.get('j_attack_max_identities', 50)
    repetitions = config.get('j_attack_repetitions', 10)
    base_seed = config.get('seed_list', [1])[0]
    max_parallel = config.get('j_attack_max_parallel', 9)
    final_k = config.get('final_k', 1)
    
    print("\n" + "="*80)
    print("J-ATTACK SCALING EXPERIMENT")
    print("="*80)
    print(f"Identity range: {min_identities} - {max_identities} (inclusive)")
    print(f"Repetitions per identity count: {repetitions}")
    print(f"Clustering: Testing k=1 to k={final_k}")
    print(f"Total iterations: {(max_identities - min_identities + 1) * repetitions * final_k}")
    print(f"Base seed: {base_seed}")
    print(f"Max parallel workers: {max_parallel}")
    print("="*80 + "\n")
    
    # Initialize J-Attack logger
    j_attack_logger = JAttackLogger(result_dir)
    
    # Build list of all tasks (identity_count, repetition)
    # Note: k-loop is handled inside each task
    tasks = []
    for num_identities in range(min_identities, max_identities + 1):
        for repetition in range(repetitions):
            iteration_seed = base_seed * 10000 + num_identities * 100 + repetition
            tasks.append((num_identities, repetition, iteration_seed))
    
    total_iterations = len(tasks)
    
    # Determine number of workers
    if max_parallel == 1:
        # Sequential execution
        print("Running in sequential mode (max_parallel=1)\n")
        completed = 0
        for num_identities, repetition, iteration_seed in tasks:
            completed += 1
            print(f"[{completed}/{total_iterations}] Identity={num_identities}, Rep={repetition+1}, Seed={iteration_seed}")
            
            try:
                # Create runner for this task (sequential mode)
                j_attack_runner = JAttackRunner(
                    data_manager=data_manager,
                    config=config,
                    matchset_threshold=matchset_threshold,
                    distance_func=distance_func,
                    result_logger=result_logger
                )
                
                # Loop through k values and track best
                best_coverage = -1
                best_results = None
                
                # First, get matchset size to determine valid k range
                temp_embeddings = j_attack_runner._select_and_get_embeddings(num_identities, iteration_seed)
                max_k = min(final_k, len(temp_embeddings))
                
                for k in range(1, max_k + 1):
                    results = j_attack_runner.run_single_iteration_with_clustering(
                        num_identities=num_identities,
                        seed=iteration_seed,
                        num_clusters=k
                    )
                    
                    # Log clustering result
                    j_attack_logger.log_clustering_result(
                        num_clusters=k,
                        identity_count=num_identities,
                        repetition=repetition,
                        coverage_percentage=results['coverage_percentage'],
                        num_covered=results['num_covered'],
                        total_matchset_size=results['total_matchset_size'],
                        best_cluster_id=results['best_cluster_id'],
                        best_cluster_size=results['best_cluster_size'],
                        seed=iteration_seed
                    )
                    
                    # Track best
                    if results['coverage_percentage'] > best_coverage:
                        best_coverage = results['coverage_percentage']
                        best_results = results
                
                # Log best result to main results CSV (if any valid k was tested)
                if best_results is not None:
                    j_attack_logger.log_iteration_result(
                        identity_count=num_identities,
                        repetition=repetition,
                        coverage_percentage=best_results['coverage_percentage'],
                        num_covered=best_results['num_covered'],
                        total_matchset_size=best_results['total_matchset_size'],
                        seed=iteration_seed
                    )
                else:
                    # No valid k values (shouldn't happen, but safety check)
                    j_attack_logger.log_iteration_result(
                        identity_count=num_identities,
                        repetition=repetition,
                        coverage_percentage=0.0,
                        num_covered=0,
                        total_matchset_size=0,
                        seed=iteration_seed
                    )
            except Exception as e:
                print(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()
                j_attack_logger.log_iteration_result(
                    identity_count=num_identities,
                    repetition=repetition,
                    coverage_percentage=0.0,
                    num_covered=0,
                    total_matchset_size=0,
                    seed=iteration_seed
                )
    else:
        # Parallel execution
        max_workers = min(max_parallel, total_iterations)
        distance_func_name = config.get('distance_func', 'euclidean')
        
        print(f"Running in parallel mode with {max_workers} workers\n")
        
        # Prepare shared data for workers (read-only)
        # Determine which dataset to use
        matchset_config = config.get('matchset', {})
        enabled_datasets = []
        for dataset_name in ['lfw', 'cfp', 'casia-webface']:
            dataset_cfg = matchset_config.get(dataset_name, {})
            num_ids = dataset_cfg.get('number_of_identities', 0)
            if num_ids != 0:
                enabled_datasets.append(dataset_name)
        
        if not enabled_datasets:
            raise ValueError("No datasets enabled in matchset configuration")
        
        primary_dataset = enabled_datasets[0]
        
        # Get embeddings and labels from data_manager
        if primary_dataset == 'lfw':
            embeddings_source = data_manager.X_all_faces
            labels = data_manager.all_faces_labels
        elif primary_dataset == 'cfp':
            embeddings_source = data_manager.cfp_embeddings
            labels = data_manager.cfp_labels
        elif primary_dataset == 'casia-webface':
            embeddings_source = data_manager.casia_webface_embeddings
            labels = data_manager.casia_webface_labels
        else:
            raise ValueError(f"Unknown dataset: {primary_dataset}")
        
        instances_per_identity = matchset_config.get(primary_dataset, {}).get('instances_per_identity', -1)
        
        print(f"Using dataset: {primary_dataset}")
        print(f"Embeddings shape: {embeddings_source.shape}")
        print(f"Number of unique identities: {len(np.unique(labels))}\n")
        
        completed = 0
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_task = {}
            for num_identities, repetition, iteration_seed in tasks:
                future = executor.submit(
                    run_single_j_attack_task_worker,
                    num_identities,
                    iteration_seed,
                    embeddings_source,
                    labels,
                    instances_per_identity,
                    config,
                    matchset_threshold,
                    distance_func_name,
                    final_k
                )
                future_to_task[future] = (num_identities, repetition, iteration_seed)
            
            # Process completed tasks as they finish
            for future in as_completed(future_to_task):
                completed += 1
                num_identities, repetition, iteration_seed = future_to_task[future]
                
                print(f"[{completed}/{total_iterations}] Completed: Identity={num_identities}, Rep={repetition+1}, Seed={iteration_seed}")
                
                try:
                    results = future.result()
                    
                    # Log all k results to clustering CSV
                    for k_result in results['all_k_results']:
                        j_attack_logger.log_clustering_result(
                            num_clusters=k_result['num_clusters'],
                            identity_count=num_identities,
                            repetition=repetition,
                            coverage_percentage=k_result['coverage_percentage'],
                            num_covered=k_result['num_covered'],
                            total_matchset_size=k_result['total_matchset_size'],
                            best_cluster_id=k_result['best_cluster_id'],
                            best_cluster_size=k_result['best_cluster_size'],
                            seed=iteration_seed
                        )
                    
                    # Log best result to main results CSV (if any valid k was tested)
                    if results['best_results'] is not None:
                        best = results['best_results']
                        j_attack_logger.log_iteration_result(
                            identity_count=num_identities,
                            repetition=repetition,
                            coverage_percentage=best['coverage_percentage'],
                            num_covered=best['num_covered'],
                            total_matchset_size=best['total_matchset_size'],
                            seed=iteration_seed
                        )
                    else:
                        # No valid k values (shouldn't happen, but safety check)
                        j_attack_logger.log_iteration_result(
                            identity_count=num_identities,
                            repetition=repetition,
                            coverage_percentage=0.0,
                            num_covered=0,
                            total_matchset_size=0,
                            seed=iteration_seed
                        )
                except Exception as e:
                    print(f"  ✗ Error: {e}")
                    import traceback
                    traceback.print_exc()
                    j_attack_logger.log_iteration_result(
                        identity_count=num_identities,
                        repetition=repetition,
                        coverage_percentage=0.0,
                        num_covered=0,
                        total_matchset_size=0,
                        seed=iteration_seed
                    )
    
    # Create summary
    print("\nCreating summary statistics...")
    j_attack_logger.create_summary()
    
    # Create plots
    print("\nGenerating plots...")
    j_attack_plotter = JAttackPlotter(result_dir)
    j_attack_plotter.create_coverage_plot()
    j_attack_plotter.create_detailed_plot()
    
    # Print final summary
    j_attack_logger.print_final_summary()


def main():
    """Main execution function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run J-Attack Scaling Experiment")
    parser.add_argument('--config_name', '--config', type=str, required=True,
                       help="YAML Configuration file (without .yaml extension)")
    args = parser.parse_args()
    
    # Load configuration
    print(f"Loading configuration: {args.config_name}")
    config = load_configuration(args.config_name)
    
    # Validate j_attack mode
    if not config.get('j_attack_mode', False):
        print("Warning: j_attack_mode not set to true in config. Continuing anyway...")
    
    # Add missing defaults
    config = add_missing_config_defaults(config)
    
    # Load face mapper model
    print(f"\nLoading face recognition model: {config['model_name']}")
    with SuppressStderr():
        face_mapper, face_mapper_unnormalizer, face_mapper_normalizer, model_input_size = \
            load_face_mapper_model(config['model_name'])
    print("Model loaded successfully")
    
    # Create result directory
    result_dir = build_result_dir(
        mode="jt-attack",
        model_name=config['model_name'],
        threshold_type=config.get('use_threshold_type', 'far001_from_below'),
    )
    os.makedirs(result_dir, exist_ok=True)
    print(f"\nResult directory: {result_dir}")

    # Save configuration at the experiment root (no config/ subdir).
    save_configuration(result_dir, config)
    
    # Initialize components
    print("\nInitializing components...")
    data_manager, result_logger, distance_func, matchset_threshold = initialize_components(
        config, face_mapper, face_mapper_normalizer, model_input_size, result_dir, device
    )
    
    # Run J-Attack experiment
    start_time = time.time()
    run_j_attack_experiment(
        config, data_manager, result_logger, distance_func, 
        matchset_threshold, result_dir
    )
    end_time = time.time()
    
    # Print execution time
    execution_time = end_time - start_time
    print(f"\nTotal execution time: {execution_time:.2f} seconds ({execution_time/3600:.2f} hours)")
    print(f"\nResults saved to: {result_dir}")
    
    # Clean up
    try:
        torch.cuda.empty_cache()
    except:
        pass


if __name__ == "__main__":
    main()

