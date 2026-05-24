"""
J-Attack Runner

Orchestrates single scaling experiment iterations.
"""
import random
import numpy as np
from masterface.optimization.factory import OptimizerManager
from masterface.metrics.coverage import CoverageCalculator
from masterface.data.cluster_manager import ClusterManager


class JAttackRunner:
    """
    Manages individual J-Attack scaling experiment iterations.
    """
    
    def __init__(self, data_manager, config, matchset_threshold,
                 distance_func, result_logger):
        """
        Initialize the J-Attack runner.

        Args:
            data_manager: DataManager instance for accessing dataset embeddings
            config: Configuration object with experiment parameters
            matchset_threshold: Threshold value for matchset coverage calculation
            distance_func: Distance function to use
            result_logger: ResultLogger instance
        """
        self.data_manager = data_manager
        self.config = config
        self.matchset_threshold = matchset_threshold
        self.distance_func = distance_func
        self.result_logger = result_logger

        # Initialize optimizer manager (always uses GA)
        self.optimizer_manager = OptimizerManager(
            optimizer_type='ga'
        )
        
        # Initialize coverage calculator
        self.coverage_calculator = CoverageCalculator(
            distance_func=distance_func,
            thresh_in_use=matchset_threshold
        )
    
    def run_single_iteration(self, num_identities, seed):
        """
        Run a single J-Attack iteration with specified number of identities.
        
        Args:
            num_identities: Number of identities to select
            seed: Random seed for this iteration
            
        Returns:
            dict: Results containing coverage_percentage, num_covered, total_matchset_size
        """
        # Set random seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        print(f"    Selecting {num_identities} identities (seed={seed})...")
        
        # Select identities and get their embeddings
        matchset_embeddings = self._select_and_get_embeddings(num_identities, seed)
        
        if matchset_embeddings is None or len(matchset_embeddings) == 0:
            raise ValueError(f"Failed to select {num_identities} identities with the given constraints")
        
        print(f"    Selected {len(matchset_embeddings)} embeddings, running optimization...")
        
        # Run optimization treating entire matchset as single cluster
        optimized_embedding = self._optimize_single_cluster(
            matchset_cluster=matchset_embeddings,
            seed=seed
        )
        
        # Calculate coverage
        coverage_results = self._calculate_coverage(
            embedding=optimized_embedding,
            matchset=matchset_embeddings
        )
        
        return coverage_results
    
    def run_single_iteration_with_clustering(self, num_identities, seed, num_clusters):
        """
        Run a single J-Attack iteration with k-means clustering.
        
        For k=1, behaves identically to run_single_iteration (single cluster).
        For k>1, creates k clusters, optimizes each independently, tests all
        against the full matchset, and returns the best result.
        
        Args:
            num_identities: Number of identities to select
            seed: Random seed for this iteration
            num_clusters: Number of clusters (k value)
            
        Returns:
            dict: Results containing coverage_percentage, num_covered, total_matchset_size,
                  best_cluster_id (1-indexed), best_cluster_size
        """
        # Set random seeds for reproducibility
        random.seed(seed)
        np.random.seed(seed)
        
        # Select identities and get their embeddings
        matchset_embeddings = self._select_and_get_embeddings(num_identities, seed)
        
        if matchset_embeddings is None or len(matchset_embeddings) == 0:
            raise ValueError(f"Failed to select {num_identities} identities with the given constraints")
        
        total_matchset_size = len(matchset_embeddings)
        
        # Handle k=1 case (single cluster - use existing logic)
        if num_clusters == 1:
            optimized_embedding = self._optimize_single_cluster(
                matchset_cluster=matchset_embeddings,
                seed=seed
            )
            
            coverage_results = self._calculate_coverage(
                embedding=optimized_embedding,
                matchset=matchset_embeddings
            )
            
            # Add cluster info
            coverage_results['best_cluster_id'] = 1
            coverage_results['best_cluster_size'] = total_matchset_size
            
            return coverage_results
        
        # Handle k>1 case (multiple clusters)
        # Perform spherical k-means clustering
        matchset_clusters, clustering_stats = ClusterManager.return_clusters(
            matchset=matchset_embeddings,
            matchset_number_of_clusters=num_clusters,
            algorithm='spherical_kmeans'
        )
        
        # Optimize each cluster and track results
        best_coverage = -1
        best_embedding = None
        best_cluster_id = -1
        best_cluster_size = -1
        
        for cluster_idx, cluster_embeddings in enumerate(matchset_clusters):
            # Optimize this cluster
            optimized_embedding = self._optimize_single_cluster(
                matchset_cluster=cluster_embeddings,
                seed=seed + cluster_idx  # Slightly different seed per cluster
            )
            
            # Calculate coverage on FULL matchset (not just the cluster)
            coverage_results = self._calculate_coverage(
                embedding=optimized_embedding,
                matchset=matchset_embeddings
            )
            
            coverage_pct = coverage_results['coverage_percentage']
            
            # Track best result
            if coverage_pct > best_coverage:
                best_coverage = coverage_pct
                best_embedding = optimized_embedding
                best_cluster_id = cluster_idx + 1  # 1-indexed
                best_cluster_size = len(cluster_embeddings)
        
        # Return best result
        final_coverage_results = self._calculate_coverage(
            embedding=best_embedding,
            matchset=matchset_embeddings
        )
        
        final_coverage_results['best_cluster_id'] = best_cluster_id
        final_coverage_results['best_cluster_size'] = best_cluster_size
        
        return final_coverage_results
    
    def _select_and_get_embeddings(self, num_identities, seed):
        """
        Select random identities and extract their embeddings.
        
        Args:
            num_identities: Number of identities to select
            seed: Random seed
            
        Returns:
            numpy.ndarray: Array of embeddings from selected identities
        """
        # Get dataset configurations from matchset config
        matchset_config = self.config.get('matchset', {})
        
        # Determine which datasets are enabled
        enabled_datasets = []
        for dataset_name in ['lfw', 'cfp', 'casia-webface']:
            dataset_cfg = matchset_config.get(dataset_name, {})
            num_ids = dataset_cfg.get('number_of_identities', 0)
            if num_ids != 0:  # -1 means use all, > 0 means use that many
                enabled_datasets.append(dataset_name)
        
        if not enabled_datasets:
            raise ValueError("No datasets enabled in matchset configuration")
        
        # For simplicity, use only the first enabled dataset
        # (Multi-dataset support could be added later if needed)
        primary_dataset = enabled_datasets[0]
        
        # Get embeddings and labels for the primary dataset
        if primary_dataset == 'lfw':
            embeddings_source = self.data_manager.X_all_faces
            labels = self.data_manager.all_faces_labels
        elif primary_dataset == 'cfp':
            if self.data_manager.cfp_embeddings is None:
                raise ValueError("CFP embeddings not loaded")
            embeddings_source = self.data_manager.cfp_embeddings
            labels = self.data_manager.cfp_labels
        elif primary_dataset == 'casia-webface':
            if self.data_manager.casia_webface_embeddings is None:
                raise ValueError("CASIA-WebFace embeddings not loaded")
            embeddings_source = self.data_manager.casia_webface_embeddings
            labels = self.data_manager.casia_webface_labels
        else:
            raise ValueError(f"Unknown dataset: {primary_dataset}")
        
        # Get instances_per_identity constraint
        instances_per_identity = matchset_config.get(primary_dataset, {}).get('instances_per_identity', -1)
        
        # Select identities using DataManager's method
        selected_identities = self.data_manager.select_identities_from_dataset(
            labels=labels,
            number_of_identities=num_identities,
            instances_per_identity=instances_per_identity,
            forbidden_identities=[]
        )
        
        if len(selected_identities) < num_identities:
            raise ValueError(
                f"Could not find {num_identities} identities with "
                f"instances_per_identity={instances_per_identity}. "
                f"Only found {len(selected_identities)}."
            )
        
        # Extract embeddings for selected identities
        matchset_embeddings = []
        for identity_id, instance_indices in selected_identities.items():
            # Determine how many instances to use
            if instances_per_identity == -1:
                num_instances = len(instance_indices)
            else:
                num_instances = min(instances_per_identity, len(instance_indices))
            
            # Add embeddings for this identity
            for idx in range(num_instances):
                chosen_index = instance_indices[idx]
                embedding = embeddings_source[chosen_index]
                # Ensure 1D embedding
                if len(embedding.shape) > 1:
                    embedding = embedding.squeeze()
                matchset_embeddings.append(embedding)
        
        # Convert to numpy array
        matchset_embeddings = np.array(matchset_embeddings)
        
        return matchset_embeddings
    
    def _optimize_single_cluster(self, matchset_cluster, seed):
        """
        Optimize for a single cluster (treating entire matchset as one cluster).
        
        Args:
            matchset_cluster: Array of embeddings to optimize for
            seed: Random seed
            
        Returns:
            numpy.ndarray: Optimized embedding
        """
        # Get optimization parameters from config
        GA_number_of_generations = self.config.get('GA_number_of_generations', 100)
        GA_sigma = 0.3  # Default from original code
        GA_population_size = self.config.get('GA_population_size', 50)
        
        # Weight parameters
        matchset_data_lock_weight = self.config.get('match_set_distance_lock_balance', 1.0)
        
        # Initialize optimizer
        optimizer = self.optimizer_manager.initialize_optimizer(
            matchset_cluster=matchset_cluster,
            matchset_data_lock_weight=matchset_data_lock_weight,
            matchset_threshold=self.matchset_threshold,
            distance_func=self.distance_func,
            GA_number_of_generations=GA_number_of_generations,
            GA_sigma=GA_sigma,
            GA_population_size=GA_population_size
        )
        
        # Run optimizer iterations
        if GA_number_of_generations > 0:
            best_embedding = self.optimizer_manager.run_iterations(
                optimizer_instance=optimizer,
                num_iterations=GA_number_of_generations,
                result_logger=self.result_logger,
                cluster_index=0,
                total_clusters=1
            )
        else:
            # When GA is bypassed (0 generations), use the mean of matchset as masterface
            print("      GA bypassed (0 generations), using mean of matchset embeddings")
            best_embedding = np.mean(matchset_cluster, axis=0)
            # L2 normalize to unit norm
            best_embedding = best_embedding / np.linalg.norm(best_embedding)
        
        # Debug: Check distances to verify optimization worked
        distances = [self.distance_func(best_embedding.reshape(1, -1), emb.reshape(1, -1)) 
                    for emb in matchset_cluster]
        print(f"      Debug - Distances to matchset: min={min(distances):.4f}, max={max(distances):.4f}, "
              f"mean={np.mean(distances):.4f}, threshold={self.matchset_threshold:.4f}")
        num_below_thresh = sum(1 for d in distances if d < self.matchset_threshold)
        print(f"      Debug - {num_below_thresh}/{len(distances)} embeddings below threshold")
        
        return best_embedding
    
    def _calculate_coverage(self, embedding, matchset):
        """
        Calculate coverage of the optimized embedding on the matchset.
        
        Args:
            embedding: Optimized embedding
            matchset: Matchset embeddings
            
        Returns:
            dict: Coverage results with keys: coverage_percentage, num_covered, total_matchset_size
        """
        # Calculate coverage using CoverageCalculator
        opened, avg_distance, num_covered = self.coverage_calculator.master_tester(
            potential_master_embedding=embedding,
            data=matchset
        )
        
        # Calculate coverage percentage
        total_size = len(matchset)
        coverage_percentage = (num_covered / total_size * 100.0) if total_size > 0 else 0.0
        
        return {
            'coverage_percentage': coverage_percentage,
            'num_covered': num_covered,
            'total_matchset_size': total_size
        }

