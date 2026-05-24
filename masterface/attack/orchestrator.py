"""
Main class for orchestrating the Dodge Personation Attack.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import torch

from masterface.utils.distance_functions import DistanceFunctions
from masterface.utils.result_logger import ResultLogger
from masterface.utils.face_mapper_wrapper import FaceMapperWrapper
from masterface.data.data_manager import DataManager
from masterface.data.set_generator import SetGenerator
from masterface.data.threshold_cache import ThresholdCache
from masterface.metrics.threshold import ThresholdCalculator
from masterface.metrics.coverage import CoverageCalculator
from masterface.optimization.factory import OptimizerManager
from masterface.attack.image_deriver import TensorflowImageDeriver, PyTorchImageDeriver
from masterface.attack.config import AttackConfig
from masterface.attack.phase1 import PhaseOneManager
from masterface.attack.phase2 import PhaseTwoManager

# Configure matplotlib to use non-GUI backend
matplotlib_backend = plt.get_backend()
if matplotlib_backend != 'Agg':
    plt.switch_backend('Agg')

class DPAttack:
    """
    Orchestrates the Dodge Personation Attack for face recognition systems.
    
    This class coordinates the phases of the attack using specialized components.
    """
    
    def __init__(self, model_name,
                 actual_model_name,
                 face_mapper,
                 img_size,
                 img_unnormalizer_function,
                 img_normalizer_function,
                 distance_func,
                 use_threshold_type,
                 matchset_threshold_coefficient,
                 seed_list,
                 result_dir,
                 
                 # Parameters grouped in dictionaries
                 GA_params,
                 
                # Match set params
                matchset_number_of_identities_list,
                matchset_instances_per_identity,
                matchset_number_of_clusters_list,
                matchset_data_lock_weight,
                 
                 # Image derivation params
                 source_face,
                 deriveImg_loss_function,
                 deriveImg_iterations,
                 clip_to_min,
                 clip_to_max,
                 deriveImg_perturbation_limit,
                 
                 # Secondary data sets
                 secondary_match_set_images_path,
                 device,
                 
                 # Detector selection
                 detector='mtcnn',
                 
                 # LFW dataset options
                 lfw_funneled=True,
                 use_lmdb=False,
                 threshold_evaluation_method='lfw_10fold',
                 flip_test=False,
                 flip_test_for_masterface=False,
                 
                 # Optimizer selection
                 optimizer_type='ga',

                 # Clustering selection
                 clustering_algorithm='kmeans',

                 # Multi-dataset params
                 matchset_datasets=None,
                 unseen_matchset_datasets=None,
                 
                 # Image saving flag
                 save_matched_images=False,
                 
                 # J-Attack integration
                 final_k=1,
                 
                 # Phase 2 RetinaFace margin
                 phase2_retinaface_margin=100,

                 # Phase 2 execution flag
                 run_phase2=True,

                 # Phase 3
                 phase3_iterations=0,
                 phase3_lr=0.01,
                 phase3_perturbation_limit=0.0,
                 ):
        """Initialize the DPAttack orchestrator with all necessary components."""
        # Store detector and LFW dataset parameters
        self.detector = detector
        self.lfw_funneled = lfw_funneled
        self.use_lmdb = use_lmdb
        
        # Store multi-dataset configurations
        self.matchset_datasets = matchset_datasets if matchset_datasets is not None else {}
        self.unseen_matchset_datasets = unseen_matchset_datasets if unseen_matchset_datasets is not None else {}
        
        # Create configuration from parameters
        self.config = self._create_config(
            model_name, actual_model_name, distance_func,
            use_threshold_type,
            matchset_threshold_coefficient,
            seed_list, GA_params, matchset_number_of_identities_list, matchset_instances_per_identity,
            matchset_number_of_clusters_list,
            matchset_data_lock_weight,
            deriveImg_loss_function, deriveImg_iterations,
            clip_to_min, clip_to_max, deriveImg_perturbation_limit,
            secondary_match_set_images_path,
            matchset_datasets=self.matchset_datasets,
            unseen_matchset_datasets=self.unseen_matchset_datasets,
            threshold_evaluation_method=threshold_evaluation_method,
            flip_test=flip_test,
            flip_test_for_masterface=flip_test_for_masterface,
            optimizer_type=optimizer_type,
            clustering_algorithm=clustering_algorithm,
            final_k=final_k,
            phase2_retinaface_margin=phase2_retinaface_margin,
            run_phase2=run_phase2,
            phase3_iterations=phase3_iterations,
            phase3_lr=phase3_lr,
        )

        # Store the device and image saving flag
        # Check if the face mapper forces CPU-only mode
        if hasattr(face_mapper, 'force_cpu_only') and face_mapper.force_cpu_only():
            print("DPAttack: Face mapper requires CPU-only mode, overriding device setting")
            self.device = 'cpu'
        else:
            self.device = device
        self.save_matched_images = save_matched_images
        self.result_dir = result_dir

        # Initialize basic components
        self._initialize_components(
            face_mapper, img_size, img_unnormalizer_function,
            img_normalizer_function,
            source_face
        )
        
        # Initialize the phase managers
        self._initialize_phase_managers()
    
    def _create_config(self, model_name, actual_model_name, distance_func,
                      use_threshold_type, p_thresh_coef, seed_list,
                      ga_params, p_id_list, p_inst_per_id,
                      p_clusters_list, p_lock_weight,
                      derive_loss, derive_iter,
                      clip_min, clip_max, derive_pert_limit, match_path, 
                      matchset_datasets=None, unseen_matchset_datasets=None,
                      threshold_evaluation_method='lfw_10fold', flip_test=False, 
                      flip_test_for_masterface=False, optimizer_type='ga',
                      clustering_algorithm='kmeans',
                      final_k=1,
                      phase2_retinaface_margin=100,
                      run_phase2=True,
                      phase3_iterations=0,
                      phase3_lr=0.01,
                      phase3_perturbation_limit=0.0):
        """Create configuration object from parameters."""
        # Create dictionaries for cleaner initialization
        ga_params = {
            'number_of_generations': ga_params['number_of_generations'],
            'sigma': ga_params['sigma'],
            'population_size': ga_params['population_size'],
            'max_parallel_clusters': ga_params['max_parallel_clusters']
        }
        
        matchset_params = {
            'number_of_identities_list': p_id_list,
            'instances_per_identity': p_inst_per_id,
            'number_of_clusters_list': p_clusters_list,
            'data_lock_weight': p_lock_weight
        }
        
        image_derivation_params = {
            'loss_function': derive_loss,
            'iterations': derive_iter,
            'clip_to_min': clip_min,
            'clip_to_max': clip_max,
            'perturbation_limit': derive_pert_limit
        }
        
        secondary_data_paths = {
            'match_set_path': match_path
        }
        
        return AttackConfig(
            model_name=model_name,
            actual_model_name=actual_model_name,
            distance_func_name=distance_func,
            use_threshold_type=use_threshold_type,
            matchset_threshold_coefficient=p_thresh_coef,
            seed_list=seed_list,
            GA_params=ga_params,
            matchset_params=matchset_params,
            image_derivation_params=image_derivation_params,
            secondary_data_paths=secondary_data_paths,
            matchset_datasets=matchset_datasets,
            unseen_matchset_datasets=unseen_matchset_datasets,
            detector=getattr(self, 'detector', 'mtcnn'),  # Use detector from constructor parameter
            threshold_evaluation_method=threshold_evaluation_method,
            flip_test=flip_test,
            flip_test_for_masterface=flip_test_for_masterface,
            optimizer_type=optimizer_type,
            clustering_algorithm=clustering_algorithm,
            final_k=final_k,
            phase2_retinaface_margin=phase2_retinaface_margin,
            run_phase2=run_phase2,
            phase3_iterations=phase3_iterations,
            phase3_lr=phase3_lr,
            phase3_perturbation_limit=phase3_perturbation_limit,
        )

    def _initialize_components(self, face_mapper, img_size, img_unnormalizer_function,
                              img_normalizer_function,
                              source_face):
        """Initialize basic components needed for the attack."""
        # --- Determine Model Type ---
        is_pytorch_model = isinstance(face_mapper.model if isinstance(face_mapper, FaceMapperWrapper) else face_mapper, torch.nn.Module)

        # Store basic parameters
        self.img_size = img_size
        self.img_unnormalizer_function = img_unnormalizer_function
        self.img_normalizer_function = img_normalizer_function
        self.source_face = source_face
        
        # Initialize result logger
        self.result_logger = ResultLogger(self.result_dir)
        
        # Initialize face descriptor wrapper
        self.face_mapper_wrapper = FaceMapperWrapper(face_mapper, device=self.device)
        
        # Initialize data manager
        self.data_manager = DataManager(
            img_size=img_size,
            img_normalizer_function=img_normalizer_function,
            model_name=self.config.actual_model_name,
            face_mapper_wrapper=self.face_mapper_wrapper,
            device=self.device,
            detector=self.detector,
            lfw_funneled=self.lfw_funneled,
            use_lmdb=self.use_lmdb,
            flip_test=self.config.flip_test
        )
        
        # Update device if DataManager forced CPU-only mode
        if self.data_manager.device != self.device:
            print(f"DPAttack: Updating device from {self.device} to {self.data_manager.device}")
            self.device = self.data_manager.device
            # Also update the FaceMapperWrapper's device
            self.face_mapper_wrapper.device = self.device
        
        # --- Get and store embedding dimension ---
        self.embedding_dim = self.data_manager.X_train.shape[2]
        print(f"Detected embedding dimension: {self.embedding_dim}") # Add confirmation print
        # -----------------------------------------
        
        # Initialize distance function
        self.distance_func = DistanceFunctions.get_distance_function(self.config.distance_func_name)
        
        # Check for cached thresholds
        cache_path = ThresholdCache.get_cache_path(
            model_name=self.config.actual_model_name,
            detector=self.config.detector,
            distance_func=self.config.distance_func_name,
            evaluation_method=self.config.threshold_evaluation_method,
            flip_test=self.config.flip_test,
            funneled=self.data_manager.lfw_funneled
        )
        
        # Initialize and calculate thresholds based on evaluation method
        if self.config.threshold_evaluation_method == 'lfw_10fold':
            # Load 10-fold data
            self.data_manager.load_10fold_data()
            
            # Try to load from cache
            if ThresholdCache.exists_and_valid(cache_path, self.config.threshold_evaluation_method):
                print(f"✓ Loading cached thresholds from: {cache_path}")
                self.threshold_calculator = ThresholdCache.load_into_calculator(
                    cache_path=cache_path,
                    X_train=self.data_manager.X_train,
                    distance_func=self.distance_func,
                    X_10fold=self.data_manager.X_10fold,
                    fold_sizes=self.data_manager.fold_sizes_10fold
                )
                for label, key in (
                    ('FAR@0.001 from below (τ↓)', 'avg_threshold_far001_from_below'),
                    ('FAR@0.001 from above (τ↑)', 'avg_threshold_far001_from_above'),
                    ('Best accuracy',             'avg_threshold_best_acc'),
                ):
                    v = getattr(self.threshold_calculator, key)
                    if v is not None:
                        print(f"  {label} (avg): {v:.4f}")
            else:
                # Calculate thresholds (cache miss)
                print("Evaluating thresholds using 10-fold cross-validation...")
                self.threshold_calculator = ThresholdCalculator(
                    X_train=self.data_manager.X_train,  # Still needed for compatibility
                    distance_func=self.distance_func,
                    X_10fold=self.data_manager.X_10fold,
                    fold_sizes=self.data_manager.fold_sizes_10fold
                )
                self.threshold_calculator.evaluate_10fold(self.data_manager.labels_10fold)
                ThresholdCache.save_from_calculator(cache_path, self.threshold_calculator, 'lfw_10fold')

            self.result_logger.save_thresholds(self.threshold_calculator, evaluation_method='lfw_10fold')
        else:
            if ThresholdCache.exists_and_valid(cache_path, self.config.threshold_evaluation_method):
                print(f"✓ Loading cached thresholds from: {cache_path}")
                self.threshold_calculator = ThresholdCache.load_into_calculator(
                    cache_path=cache_path,
                    X_train=self.data_manager.X_train,
                    distance_func=self.distance_func,
                    X_test=self.data_manager.X_test
                )
                for label, key in (
                    ('FAR@0.001 from below (τ↓)', 'threshold_far001_from_below'),
                    ('FAR@0.001 from above (τ↑)', 'threshold_far001_from_above'),
                    ('Best accuracy',             'threshold_best_acc'),
                ):
                    v = getattr(self.threshold_calculator, key)
                    if v is not None:
                        print(f"  {label}: {v:.4f}")
            else:
                print("Evaluating thresholds using train/test split...")
                self.threshold_calculator = ThresholdCalculator(
                    X_train=self.data_manager.X_train,
                    distance_func=self.distance_func,
                    X_test=self.data_manager.X_test
                )
                self.threshold_calculator.obtain_threshold()
                self.threshold_calculator.calc_metrics_in_a_stack()
                self.threshold_calculator.obtain_best_001_far()
                ThresholdCache.save_from_calculator(cache_path, self.threshold_calculator, 'lfw_train_test')

            self.result_logger.save_thresholds(self.threshold_calculator, evaluation_method='lfw_train_test')

        # Resolve which of the three thresholds this run uses.
        threshold_type = self.config.use_threshold_type
        VALID = ('far001_from_below', 'far001_from_above', 'best_acc')
        if threshold_type not in VALID:
            raise ValueError(
                f"Unknown use_threshold_type '{threshold_type}'. "
                f"Valid options: {VALID}"
            )
        if self.config.threshold_evaluation_method == 'lfw_10fold':
            self.thresh_in_use = getattr(self.threshold_calculator, f'avg_threshold_{threshold_type}')
        else:
            self.thresh_in_use = getattr(self.threshold_calculator, f'threshold_{threshold_type}')
        if self.thresh_in_use is None:
            raise ValueError(
                f"Threshold '{threshold_type}' not available for this configuration "
                f"(no candidate FAR satisfied the direction constraint)."
            )
        
        # Apply threshold coefficients
        self.matchset_threshold = self.thresh_in_use * self.config.matchset_threshold_coefficient
        
        # Initialize coverage calculator
        self.coverage_calculator = CoverageCalculator(
            distance_func=self.distance_func,
            thresh_in_use=self.thresh_in_use
        )
        
        # Initialize set generator
        self.set_generator = SetGenerator(
            self.data_manager,
            self.config.clustering_algorithm
        )
        
        # Process source face with configured detector
        self.source_face = self.face_mapper_wrapper.preprocess_face_with_detection(
            source_face, self.img_size, self.img_normalizer_function, detector=self.config.detector
        )
        
        # Ensure model is on GPU before extracting embeddings (for PyTorch models)
        self.data_manager.ensure_model_on_gpu()
        
        # Extract source face embedding for distance calculations
        self.source_face_embedding = self.face_mapper_wrapper.return_embeddings(
            self.source_face.reshape(1, self.img_size, self.img_size, 3),
            self.img_normalizer_function
        )
        print(f"Extracted source face embedding: shape {self.source_face_embedding.shape}")
        
        # Load secondary images
        self.secondary_match_set_images = self.face_mapper_wrapper.return_embeddings(
            self.data_manager.load_images(self.config.secondary_match_set_images_path),
            self.img_normalizer_function
        )

        # --- Initialize Correct Image Deriver ---
        if is_pytorch_model:
            print("Initializing PyTorchImageDeriver...")
            self.image_deriver = PyTorchImageDeriver(
                face_mapper=self.face_mapper_wrapper.model,
                source_face=self.source_face,
                deriveImg_loss_function=self.config.deriveImg_loss_function,
                deriveImg_iterations=self.config.deriveImg_iterations,
                clip_to_min=self.config.clip_to_min,
                clip_to_max=self.config.clip_to_max,
                deriveImg_perturbation_limit=self.config.deriveImg_perturbation_limit,
                img_size=self.img_size,
                result_logger=self.result_logger,
                device=self.device
            )
        else:
            print("Initializing TensorflowImageDeriver...")
            self.image_deriver = TensorflowImageDeriver(
                face_mapper=self.face_mapper_wrapper.model,
                source_face=self.source_face,
                deriveImg_loss_function=self.config.deriveImg_loss_function,
                deriveImg_iterations=self.config.deriveImg_iterations,
                clip_to_min=self.config.clip_to_min,
                clip_to_max=self.config.clip_to_max,
                deriveImg_perturbation_limit=self.config.deriveImg_perturbation_limit,
                img_size=self.img_size,
                result_logger=self.result_logger
            )
    
    def _initialize_phase_managers(self):
        """Initialize managers for each phase of the attack."""
        # Initialize phase one (optimization) manager
        self.phase_one_manager = PhaseOneManager(
            optimizer_manager=OptimizerManager(
                optimizer_type=self.config.optimizer_type
            ),
            coverage_calculator=self.coverage_calculator,
            result_logger=self.result_logger,
            max_parallel_clusters=self.config.GA_max_parallel_clusters,
            final_k=self.config.final_k,
            source_face_embedding=self.source_face_embedding,
            distance_func=self.distance_func
        )
        
        # Initialize phase two (image derivation) manager
        self.phase_two_manager = PhaseTwoManager(
            image_deriver=self.image_deriver,
            coverage_calculator=self.coverage_calculator,
            result_logger=self.result_logger,
            img_size=self.img_size,
            img_unnormalizer_function=self.img_unnormalizer_function,
            embedding_dim=self.embedding_dim,
            save_matched_images=self.save_matched_images,
            data_manager=self.data_manager,
            flip_test_for_masterface=self.config.flip_test_for_masterface,
            detector=self.config.detector,
            phase2_retinaface_margin=self.config.phase2_retinaface_margin,
            source_face_embedding=self.source_face_embedding,
            distance_func=self.distance_func,
            img_normalizer_function=self.img_normalizer_function,
            phase3_iterations=self.config.phase3_iterations,
            phase3_lr=self.config.phase3_lr,
            phase3_perturbation_limit=self.config.phase3_perturbation_limit
        )
    
    def _validate_inputs(self):
        """Validate configuration parameters."""
        valid_threshold_types = ('far001_from_below', 'far001_from_above', 'best_acc')
        assert self.config.use_threshold_type in valid_threshold_types, (
            f"use_threshold_type must be one of {valid_threshold_types}, "
            f"got '{self.config.use_threshold_type}'"
        )
    
    def _load_all_datasets(self):
        """Load all datasets based on multi-dataset configuration.
        Loads ALL identities/instances from each dataset - allocation happens in set_generator."""
        # Combine matchset and unseen_matchset datasets to determine which to load
        all_datasets_config = {}
        
        # Merge configurations from matchset and unseen_matchset
        for dataset_name, config in self.config.matchset_datasets.items():
            all_datasets_config[dataset_name] = config
        for dataset_name, config in self.config.unseen_matchset_datasets.items():
            if dataset_name not in all_datasets_config:
                all_datasets_config[dataset_name] = config
        
        # Load each dataset (load ALL identities - allocation happens in set_generator)
        for dataset_name, config in all_datasets_config.items():
            # Check if this dataset has non-zero identities in any of the sets
            matchset_ids = self.config.matchset_datasets.get(dataset_name, {}).get('number_of_identities', 0)
            unseen_ids = self.config.unseen_matchset_datasets.get(dataset_name, {}).get('number_of_identities', 0)
            
            if matchset_ids == 0 and unseen_ids == 0:
                continue
            
            # Load dataset based on name - load ALL identities with instances_per_identity setting
            if dataset_name == 'cfp':
                directory = config.get('directory')
                instances_per_identity = config.get('instances_per_identity', -1)
                detector = config.get('detector')
                if directory:
                    self.data_manager.load_cfp_data(
                        cfp_directory=directory,
                        instances_per_identity=instances_per_identity,
                        detector=detector
                    )
            elif dataset_name == 'casia-webface':
                directory = config.get('directory')
                instances_per_identity = config.get('instances_per_identity', -1)
                detector = config.get('detector')
                if directory:
                    self.data_manager.load_casia_webface_data(
                        casia_webface_directory=directory,
                        instances_per_identity=instances_per_identity,
                        detector=detector
                    )
            elif dataset_name == 'ms1m_top_10k_train':
                instances_per_identity = config.get('instances_per_identity', -1)
                detector = config.get('detector')
                self.data_manager.load_ms1m_data(
                    split='train',
                    instances_per_identity=instances_per_identity,
                    detector=detector
                )
            elif dataset_name == 'ms1m_top_10k_val':
                instances_per_identity = config.get('instances_per_identity', -1)
                detector = config.get('detector')
                self.data_manager.load_ms1m_data(
                    split='val',
                    instances_per_identity=instances_per_identity,
                    detector=detector
                )
            elif dataset_name == 'custom_directory':
                directory = config.get('directory')
                instances_per_identity = config.get('instances_per_identity', -1)
                detector = config.get('detector')
                if directory:
                    self.data_manager.load_custom_directory_data(
                        custom_directory=directory,
                        instances_per_identity=instances_per_identity,
                        detector=detector
                    )
            # Add more datasets here in the future if needed
    
    def train(self):
        """
        Train the attack model using the provided parameters.
        
        This is the main method to run the complete attack process.
        """
        # Validate inputs before starting
        self._validate_inputs()
        
        # Load all datasets based on multi-dataset configuration
        self._load_all_datasets()
        
        # Iterate through all combinations of parameters
        for matchset_clusters_val in self.config.matchset_number_of_clusters_list:
            for matchset_val in self.config.matchset_number_of_identities_list:
                for seed in self.config.seed_list:
                    print(f'\n\nStarting training for matchset_clusters_val: {matchset_clusters_val} of {self.config.matchset_number_of_clusters_list}, '
                          f'MatchSet: {matchset_val} of {self.config.matchset_number_of_identities_list}, '
                          f'seed: {seed} of {self.config.seed_list}')
                    
                    # Create matchset and unseen matchset with allocation system
                    matchset, matchset_labels, matchset_clusters, matchset_indices, secondary_matchset_images, unseen_matchset, unseen_matchset_labels, clustering_stats = self.set_generator.create_matchset(
                        matchset_number_of_clusters=matchset_clusters_val,
                        matchset_number_of_identities=matchset_val,
                        matchset_instances_per_identity=self.config.matchset_instances_per_identity,
                        secondary_match_set_images=self.secondary_match_set_images,
                        secondary_match_set_path=self.config.secondary_match_set_images_path,
                        seed=seed,
                        matchset_datasets_config=self.config.matchset_datasets,
                        unseen_matchset_datasets_config=self.config.unseen_matchset_datasets,
                        result_path=self.result_logger.dir_config
                    )
                    
                    # Save clustering statistics to CSV
                    self.result_logger.save_clustering_stats(
                        seed=seed,
                        algorithm=self.config.clustering_algorithm,
                        num_clusters_requested=matchset_clusters_val,
                        clustering_stats=clustering_stats
                    )
                    
                    # Run phase one (genetic algorithm)
                    ga_outputs = self.phase_one_manager.run_ga_phase(
                        matchset_clusters=matchset_clusters,
                        matchset=matchset,
                        matchset_data_lock_weight=self.config.matchset_data_lock_weight,
                        matchset_threshold=self.matchset_threshold,
                        distance_func=self.distance_func,
                        GA_number_of_generations=self.config.GA_number_of_generations,
                        GA_sigma=self.config.GA_sigma,
                        GA_population_size=self.config.GA_population_size,
                        seed=seed,
                        unseen_matchset=unseen_matchset,
                        matchset_labels=matchset_labels,
                        unseen_matchset_labels=unseen_matchset_labels
                    )
                    
                    # Check if Phase 2 should be skipped
                    if not self.config.run_phase2:
                        print(f'Skipping Phase 2 (run_phase2=false in config)')
                        continue
                    
                    # Ensure model is on GPU before Phase 2 (lazy loading)
                    self.data_manager.ensure_model_on_gpu()
                    
                    # Run phase two (image derivation)
                    print(f'Starting image derivation phase for matchset_clusters_val: {matchset_clusters_val} of {self.config.matchset_number_of_clusters_list}, '
                          f'MatchSet: {matchset_val} of {self.config.matchset_number_of_identities_list}, '
                          f'seed: {seed} of {self.config.seed_list}')
                    
                    derived_images_list, candidate_embeddings_list = self.phase_two_manager.run_derivation_phase(
                        candidate_embeddings=ga_outputs,
                        matchset=matchset,
                        seed=seed,
                        normalizer_function=self.img_normalizer_function,
                        face_mapper_model=self.face_mapper_wrapper.model,
                        source_face=self.source_face,
                        matchset_indices=matchset_indices,
                        secondary_matchset_images=secondary_matchset_images,
                        unseen_matchset=unseen_matchset,
                        matchset_labels=matchset_labels,
                        unseen_matchset_labels=unseen_matchset_labels
                    )
                    
                    # Calculate and save direct embeddings (without face detection)
                    self.phase_two_manager.calculate_and_save_direct_embeddings(
                        derived_images_list=derived_images_list,
                        candidate_embeddings_list=candidate_embeddings_list,
                        matchset=matchset,
                        unseen_matchset=unseen_matchset,
                        matchset_labels=matchset_labels,
                        unseen_matchset_labels=unseen_matchset_labels,
                        seed=seed,
                        cluster_count=matchset_clusters_val,
                        normalizer_function=self.img_normalizer_function,
                        face_mapper_model=self.face_mapper_wrapper.model,
                        source_face=self.source_face
                    ) 