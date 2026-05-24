"""
Configuration class for the DodgePersonationAttack.
"""

class AttackConfig:
    """Stores configuration parameters for the DPAttack."""
    
    def __init__(self, model_name, actual_model_name,
                 distance_func_name, use_threshold_type,
                 matchset_threshold_coefficient,
                 seed_list, GA_params, matchset_params, 
                 image_derivation_params, secondary_data_paths, 
                 matchset_datasets=None, unseen_matchset_datasets=None,
                 detector='mtcnn', threshold_evaluation_method='lfw_10fold',
                 flip_test=False, flip_test_for_masterface=False, optimizer_type='ga',
                 clustering_algorithm='kmeans',
                 final_k=1,
                 phase2_retinaface_margin=100,
                 run_phase2=True,
                 phase3_iterations=0,
                 phase3_lr=0.01,
                 phase3_perturbation_limit=0.0):
        """
        Initialize attack configuration.

        Args:
            model_name: Name for the results folder
            actual_model_name: Actual name of the face recognition model
            distance_func_name: Name of distance function to use
            use_threshold_type: Which threshold to use for the matchset.
                Options: 'far001_from_below' (τ↓, conservative),
                         'far001_from_above' (τ↑, permissive),
                         'best_acc' (highest accuracy).
                Default: 'far001_from_below'.
            matchset_threshold_coefficient: Coefficient for matchset threshold
            seed_list: List of random seeds to use
            GA_params: Dictionary of genetic algorithm parameters
            matchset_params: Dictionary of matchset parameters
            image_derivation_params: Dictionary of image derivation parameters
            secondary_data_paths: Dictionary of paths to secondary data
            optimizer_type: Type of optimizer (must be 'ga')
            clustering_algorithm: Clustering algorithm - 'kmeans', 'spherical_kmeans', 'kmedoids', or 'spherical_kmedoids'
            final_k: Maximum number of sub-clusters to test within each main cluster (default: 1)
                     When final_k=1, behaves identically to standard optimization.
                     When final_k>1, tests k=1,2,...,final_k sub-clustering approaches per main cluster.
            phase2_retinaface_margin: Margin (in pixels) to add around image before RetinaFace detection
                     in Phase 2. Set to 0 to disable margin padding. Default: 100.
            run_phase2: If True, run Phase 2 (image derivation). If False, skip Phase 2 and only
                     run Phase 1 (optimization). Default: True.
            phase3_iterations: Number of Phase 3 optimization iterations. Phase 3 runs
                     after Phase 2 and optimizes through the full evaluation pipeline
                     (RetinaFace detection + alignment + model) to reduce embedding drift.
                     Only effective when detector='retinaface' and model is PyTorch.
                     Set to 0 to disable. Recommended: 50-100. Default: 0.
            phase3_lr: Learning rate for Phase 3 optimization. Default: 0.01.
            phase3_perturbation_limit: Maximum allowed deviation from Phase 2 output
                     during Phase 3 (in normalized pixel space). Constrains Phase 3 to make
                     only small adjustments. Set to 0 to disable clamping (no limit).
                     Recommended: 0.02-0.05. Default: 0.0.
        """
        self.model_name = model_name
        self.actual_model_name = actual_model_name
        self.detector = detector
        self.clustering_algorithm = clustering_algorithm
        self.distance_func_name = distance_func_name
        
        valid_threshold_types = ('far001_from_below', 'far001_from_above', 'best_acc')
        if use_threshold_type not in valid_threshold_types:
            raise ValueError(
                f"use_threshold_type must be one of {valid_threshold_types}, "
                f"got '{use_threshold_type}'"
            )
        self.use_threshold_type = use_threshold_type
        self.threshold_evaluation_method = threshold_evaluation_method
        self.flip_test = flip_test
        self.flip_test_for_masterface = flip_test_for_masterface
        self.matchset_threshold_coefficient = matchset_threshold_coefficient
        self.seed_list = seed_list
        
        # Optimizer type
        assert optimizer_type == 'ga', \
            f"optimizer_type must be 'ga', got '{optimizer_type}'"
        self.optimizer_type = optimizer_type

        # Genetic Algorithm params
        self.GA_number_of_generations = GA_params.get('number_of_generations')
        self.GA_sigma = GA_params.get('sigma')
        self.GA_population_size = GA_params.get('population_size')
        self.GA_max_parallel_clusters = GA_params.get('max_parallel_clusters', None)
        
        # Matchset params
        self.matchset_number_of_identities_list = matchset_params.get('number_of_identities_list')
        self.matchset_instances_per_identity = matchset_params.get('instances_per_identity')
        self.matchset_number_of_clusters_list = matchset_params.get('number_of_clusters_list')
        self.matchset_data_lock_weight = matchset_params.get('data_lock_weight')
        
        # Image derivation params
        self.deriveImg_loss_function = image_derivation_params.get('loss_function')
        self.deriveImg_iterations = image_derivation_params.get('iterations')
        self.clip_to_min = image_derivation_params.get('clip_to_min')
        self.clip_to_max = image_derivation_params.get('clip_to_max')
        self.deriveImg_perturbation_limit = image_derivation_params.get('perturbation_limit')
        
        # Secondary data paths (deprecated - kept for backward compatibility)
        self.secondary_match_set_images_path = secondary_data_paths.get('match_set_path', '')
        
        # Multi-dataset configuration
        # Each dataset dict contains: {number_of_identities, detector, seed, instances_per_identity, directory}
        self.matchset_datasets = matchset_datasets if matchset_datasets is not None else {}
        self.unseen_matchset_datasets = unseen_matchset_datasets if unseen_matchset_datasets is not None else {}
        
        # J-Attack integration: sub-clustering within each main cluster
        # final_k=1 gives identical results to standard optimization
        self.final_k = final_k
        
        # Phase 2 RetinaFace margin padding
        self.phase2_retinaface_margin = phase2_retinaface_margin
        
        # Phase 2 execution flag
        self.run_phase2 = run_phase2

        # Phase 3 (for RetinaFace)
        self.phase3_iterations = phase3_iterations
        self.phase3_lr = phase3_lr
        self.phase3_perturbation_limit = phase3_perturbation_limit