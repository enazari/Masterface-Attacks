"""
Manages the first phase of the attack (optimization phase).
"""
import numpy as np
import multiprocessing as mp
from multiprocessing import Pool
from masterface.data.cluster_manager import ClusterManager


# Module-level function for parallel sub-cluster optimization (must be picklable)
def _optimize_sub_cluster_worker(args):
    """
    Worker function to optimize a single sub-cluster (used by multiprocessing).
    
    This is a module-level function (not a method) to allow pickling for multiprocessing.
    
    Args:
        args: Tuple containing all necessary parameters for optimization
        
    Returns:
        Tuple of (k, sub_cluster_idx, optimized_embedding)
    """
    (k, sub_cluster_idx, sub_cluster, matchset_data_lock_weight,
     matchset_threshold, distance_func,
     GA_number_of_generations, GA_sigma, GA_population_size,
     optimizer_type) = args

    # Import here to avoid circular imports and ensure pickling works
    from masterface.optimization.factory import OptimizerManager

    # Create optimizer manager for this worker
    optimizer_manager = OptimizerManager(
        optimizer_type=optimizer_type
    )
    
    # Initialize optimizer for this sub-cluster
    optimizer = optimizer_manager.initialize_optimizer(
        matchset_cluster=sub_cluster,
        matchset_data_lock_weight=matchset_data_lock_weight,
        matchset_threshold=matchset_threshold,
        distance_func=distance_func,
        GA_number_of_generations=GA_number_of_generations,
        GA_sigma=GA_sigma,
        GA_population_size=GA_population_size
    )
    
    # Run optimizer iterations (suppress logging)
    optimized_embedding = optimizer_manager.run_iterations(
        optimizer_instance=optimizer,
        num_iterations=GA_number_of_generations,
        result_logger=None,  # Suppress logging
        cluster_index=0,
        total_clusters=1
    )
    
    return (k, sub_cluster_idx, optimized_embedding)


class PhaseOneManager:
    """Manages the first phase of the attack (optimization phase)."""
    
    def __init__(self, optimizer_manager, coverage_calculator, result_logger, max_parallel_clusters=None, final_k=1, source_face_embedding=None, distance_func=None):
        """
        Initialize the phase one manager.
        
        Args:
            optimizer_manager: OptimizerManager instance
            coverage_calculator: CoverageCalculator instance
            result_logger: ResultLogger instance
            max_parallel_clusters: Maximum number of clusters to process in parallel at once
                                   None: Process all clusters in parallel
                                   1: Sequential processing (no parallelism)
                                   N: Process N clusters at a time in batches
            final_k: Maximum number of sub-clusters to test within each main cluster (default: 1)
                     When final_k=1, behaves identically to standard optimization.
                     When final_k>1, tests k=1,2,...,final_k sub-clustering approaches per main cluster.
            source_face_embedding: Embedding of the original source face for distance calculation
            distance_func: Distance function to use for calculating distance to source face
        """
        self.optimizer_manager = optimizer_manager
        self.coverage_calculator = coverage_calculator
        self.result_logger = result_logger
        self.max_parallel_clusters = max_parallel_clusters
        self.final_k = final_k
        self.source_face_embedding = source_face_embedding
        self.distance_func = distance_func
    
    def _process_cluster_standard(self, args):
        """
        Process a single cluster with standard optimization (final_k=1).
        
        This is the original behavior - optimize the cluster directly without sub-clustering.
        Used when final_k=1 for backward compatibility.
        
        Args:
            args: Tuple containing (index, cluster, and other necessary parameters)
            
        Returns:
            Tuple containing (ga_output, unlockeds_results)
        """
        (index, cluster, matchset_data_lock_weight,
         matchset_threshold, distance_func, GA_number_of_generations,
         GA_sigma, GA_population_size, matchset, seed, cluster_count, unseen_matchset) = args
        
        # Initialize optimizer
        optimizer = self.optimizer_manager.initialize_optimizer(
            matchset_cluster=cluster,
            matchset_data_lock_weight=matchset_data_lock_weight,
            matchset_threshold=matchset_threshold,
            distance_func=distance_func,
            GA_number_of_generations=GA_number_of_generations,
            GA_sigma=GA_sigma,
            GA_population_size=GA_population_size
        )
        
        # Run optimizer iterations
        best_ind = self.optimizer_manager.run_iterations(
            optimizer_instance=optimizer,
            num_iterations=GA_number_of_generations,
            result_logger=self.result_logger,
            cluster_index=index,
            total_clusters=cluster_count
        )
        
        # Store the best individual
        ga_output = best_ind.reshape(1, -1)
        
        # Calculate coverage
        unlockeds_results = self._evaluate_embedding(
            embedding=best_ind,
            embedding_index=index,
            cluster_count=cluster_count,
            method_name='Phase-1',
            matchset=matchset,
            seed=seed,
            unseen_matchset=unseen_matchset
        )
        
        return ga_output, unlockeds_results
    
    def _process_cluster_with_parallel_jattack(self, index, cluster, 
                                                matchset_data_lock_weight,
                                                matchset_threshold, distance_func,
                                                GA_number_of_generations, GA_sigma, GA_population_size,
                                                matchset, seed, cluster_count, unseen_matchset):
        """
        Process a single main cluster with parallel J-Attack sub-cluster optimization.
        
        For final_k > 1: Collects all sub-cluster optimization tasks and runs them in parallel.
        
        Args:
            index: Main cluster index
            cluster: Main cluster embeddings
            ... (other optimization parameters)
            
        Returns:
            Tuple containing (ga_output, unlockeds_results) for the best embedding
        """
        main_cluster = cluster
        main_cluster_size = len(main_cluster)
        
        # Determine max k (cannot exceed cluster size)
        max_k = min(self.final_k, main_cluster_size)
        
        print(f"\n  Main cluster {index+1}/{cluster_count}: {main_cluster_size} embeddings, testing k=1 to k={max_k}")
        
        # Collect all sub-cluster optimization tasks
        tasks = []
        for k in range(1, max_k + 1):
            if k == 1:
                # k=1: treat the entire main cluster as a single sub-cluster
                sub_clusters = [main_cluster]
            else:
                # k>1: perform spherical k-means sub-clustering
                sub_clusters, _ = ClusterManager.return_clusters(
                    matchset=main_cluster,
                    matchset_number_of_clusters=k,
                    algorithm='spherical_kmeans'
                )
            
            # Create task for each sub-cluster
            for sub_cluster_idx, sub_cluster in enumerate(sub_clusters):
                task_args = (
                    k, sub_cluster_idx, sub_cluster,
                    matchset_data_lock_weight,
                    matchset_threshold, distance_func,
                    GA_number_of_generations, GA_sigma, GA_population_size,
                    self.optimizer_manager.optimizer_type
                )
                tasks.append(task_args)
        
        total_tasks = len(tasks)
        print(f"    Created {total_tasks} optimization tasks (1+2+...+{max_k} sub-clusters)")
        
        # Determine number of parallel workers (respect max_parallel_clusters setting)
        if self.max_parallel_clusters is not None:
            n_processes = min(total_tasks, self.max_parallel_clusters)
        else:
            n_processes = min(total_tasks, max(1, mp.cpu_count() - 2))
        print(f"    Running with {n_processes} parallel workers...")
        
        # Track best result across all optimizations
        best_coverage = -1
        best_embedding = None
        best_k = -1
        best_sub_idx = -1
        
        # Run tasks in parallel with progress tracking
        completed = 0
        with Pool(n_processes) as pool:
            # Use imap_unordered for progress tracking as tasks complete
            for k, sub_cluster_idx, optimized_embedding in pool.imap_unordered(_optimize_sub_cluster_worker, tasks):
                completed += 1
                
                # Evaluate against FULL main cluster
                _, _, num_covered = self.coverage_calculator.master_tester(
                    potential_master_embedding=optimized_embedding,
                    data=main_cluster
                )
                
                coverage_pct = (num_covered / main_cluster_size * 100.0) if main_cluster_size > 0 else 0.0
                
                # Track best result
                if coverage_pct > best_coverage:
                    best_coverage = coverage_pct
                    best_embedding = optimized_embedding
                    best_k = k
                    best_sub_idx = sub_cluster_idx
                
                # Print progress
                print(f"      [{completed}/{total_tasks}] k={k} sub={sub_cluster_idx+1}: {coverage_pct:.2f}% coverage (best so far: k={best_k} sub={best_sub_idx+1} {best_coverage:.2f}%)")
        
        print(f"    ✓ Best result: k={best_k}, sub-cluster {best_sub_idx+1}, coverage={best_coverage:.2f}%")
        
        # If no valid result (shouldn't happen), fall back to mean
        if best_embedding is None:
            best_embedding = np.mean(main_cluster, axis=0)
            best_embedding = best_embedding / np.linalg.norm(best_embedding)
        
        # Store the best individual
        ga_output = best_embedding.reshape(1, -1)
        
        # Calculate final coverage for logging (using best embedding against full matchset)
        unlockeds_results = self._evaluate_embedding(
            embedding=best_embedding,
            embedding_index=index,
            cluster_count=cluster_count,
            method_name='Phase-1',
            matchset=matchset,
            seed=seed,
            unseen_matchset=unseen_matchset
        )
        
        return ga_output, unlockeds_results

    def run_ga_phase(self, matchset_clusters, matchset, 
                     matchset_data_lock_weight,
                     matchset_threshold, distance_func,
                     GA_number_of_generations, GA_sigma, GA_population_size, seed, 
                     cfp_unseen_embeddings=None, unseen_datasets_embeddings_dict=None, unseen_matchset=None,
                     matchset_labels=None, unseen_matchset_labels=None):
        """
        Run the optimization phase of the attack.
        
        Parallelism strategy depends on final_k:
        - final_k=1: Parallelize main clusters (original behavior)
        - final_k>1: Process main clusters sequentially, parallelize sub-cluster optimizations
        
        Args:
            matchset_clusters: Clusters of match set
            matchset: Match set data
            matchset_data_lock_weight: Weight for match set data lock
            matchset_threshold: Threshold for match set
            distance_func: Distance function to use
            GA_number_of_generations: Number of generations/iterations
            GA_sigma: Sigma parameter (for GA)
            GA_population_size: Population size (for GA)
            seed: Random seed
            cfp_unseen_embeddings: (deprecated) Use unseen_matchset instead
            unseen_datasets_embeddings_dict: (deprecated) Use unseen_matchset instead
            unseen_matchset: Combined unseen matchset array from all datasets
            matchset_labels: Identity labels for matchset (for identity-level metrics)
            unseen_matchset_labels: Identity labels for unseen matchset (for identity-level metrics)
            
        Returns:
            List of optimizer outputs
        """
        # Backward compatibility handling
        if unseen_matchset is None:
            if unseen_datasets_embeddings_dict is not None:
                # Convert old dict format to single array (use first dataset)
                for dataset_name, embeddings in unseen_datasets_embeddings_dict.items():
                    unseen_matchset = embeddings
                    break
            elif cfp_unseen_embeddings is not None:
                unseen_matchset = cfp_unseen_embeddings
        
        cluster_count = len(matchset_clusters)
        method_name = 'Phase-1'
        
        # Choose parallelism strategy based on final_k
        if self.final_k == 1:
            # Standard mode: parallelize main clusters
            results = self._run_ga_phase_standard(
                matchset_clusters, matchset,
                matchset_data_lock_weight,
                matchset_threshold, distance_func,
                GA_number_of_generations, GA_sigma, GA_population_size, seed,
                cluster_count, unseen_matchset,
                matchset_labels, unseen_matchset_labels
            )
        else:
            # J-Attack mode: process main clusters sequentially, parallelize sub-clusters
            print(f"  J-Attack mode (final_k={self.final_k}): Processing main clusters sequentially, parallelizing sub-cluster optimizations")
            results = self._run_ga_phase_jattack(
                matchset_clusters, matchset,
                matchset_data_lock_weight,
                matchset_threshold, distance_func,
                GA_number_of_generations, GA_sigma, GA_population_size, seed,
                cluster_count, unseen_matchset,
                matchset_labels, unseen_matchset_labels
            )
        
        # Unpack results
        ga_outputs = []
        unlockeds_for_ga_matchset = []
        unlockeds_for_ga_cfp = []
        
        for ga_output, unlockeds_results in results:
            ga_outputs.append(ga_output)
            unlockeds_for_ga_matchset.append(unlockeds_results[0])
            # Collect CFP results if available
            if len(unlockeds_results) > 1 and unlockeds_results[1] is not None:
                unlockeds_for_ga_cfp.append(unlockeds_results[1])
        
        # Save global coverage results (only if using old unlockeds format)
        # When using identity-level metrics, unlockeds are None
        if unlockeds_for_ga_matchset and unlockeds_for_ga_matchset[0] is not None:
            self.result_logger.save_to_csv_global(
                pset_unlockeds=unlockeds_for_ga_matchset,
                method_name=method_name,
                clstr_count=cluster_count,
                seed=seed,
                cfp_unlockeds=unlockeds_for_ga_cfp if len(unlockeds_for_ga_cfp) > 0 else None
            )
        else:
            # For identity-level metrics, compute accumulative coverage (union across all clusters)
            # Extract embeddings from ga_outputs (each is shape (1, embedding_dim))
            embeddings_list = [ga_output[0] for ga_output in ga_outputs]
            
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
                ssim=-2,
                unseen_metrics=acc_unseen_metrics
            )
        
        return ga_outputs
    
    def _run_ga_phase_standard(self, matchset_clusters, matchset,
                               matchset_data_lock_weight,
                               matchset_threshold, distance_func,
                               GA_number_of_generations, GA_sigma, GA_population_size, seed,
                               cluster_count, unseen_matchset,
                               matchset_labels=None, unseen_matchset_labels=None):
        """
        Run GA phase with standard parallelism (parallelize main clusters).
        
        Used when final_k=1 for backward compatibility.
        """
        # Store labels for use in evaluation
        self.matchset_labels = matchset_labels
        self.unseen_matchset_labels = unseen_matchset_labels
        
        # Prepare arguments for each cluster (standard mode - no final_k in args)
        cluster_args = [
            (i, cluster, matchset_data_lock_weight,
             matchset_threshold, distance_func, GA_number_of_generations,
             GA_sigma, GA_population_size, matchset, seed, cluster_count, unseen_matchset)
            for i, cluster in enumerate(matchset_clusters)
        ]
        
        if self.max_parallel_clusters is None:
            # Process all clusters in parallel (default behavior)
            n_processes = max(1, mp.cpu_count() - 2)
            with Pool(n_processes) as pool:
                results = pool.map(self._process_cluster_standard, cluster_args)
        elif self.max_parallel_clusters == 1:
            # Sequential processing (no parallelism)
            results = [self._process_cluster_standard(args) for args in cluster_args]
        else:
            # Process in batches of max_parallel_clusters
            results = []
            for batch_start in range(0, len(cluster_args), self.max_parallel_clusters):
                batch = cluster_args[batch_start:batch_start + self.max_parallel_clusters]
                n_processes = min(len(batch), max(1, mp.cpu_count() - 2))
                print(f"Processing batch of {len(batch)} clusters (clusters {batch_start+1}-{batch_start+len(batch)} of {len(cluster_args)})")
                with Pool(n_processes) as pool:
                    batch_results = pool.map(self._process_cluster_standard, batch)
                results.extend(batch_results)
        
        return results
    
    def _run_ga_phase_jattack(self, matchset_clusters, matchset,
                              matchset_data_lock_weight,
                              matchset_threshold, distance_func,
                              GA_number_of_generations, GA_sigma, GA_population_size, seed,
                              cluster_count, unseen_matchset,
                              matchset_labels=None, unseen_matchset_labels=None):
        """
        Run GA phase with J-Attack parallelism (parallelize sub-clusters within each main cluster).
        
        Used when final_k > 1.
        Main clusters are processed sequentially, but sub-cluster optimizations are parallelized.
        """
        # Store labels for use in evaluation
        self.matchset_labels = matchset_labels
        self.unseen_matchset_labels = unseen_matchset_labels
        
        results = []
        
        # Process each main cluster sequentially
        for i, cluster in enumerate(matchset_clusters):
            result = self._process_cluster_with_parallel_jattack(
                index=i,
                cluster=cluster,
                matchset_data_lock_weight=matchset_data_lock_weight,
                matchset_threshold=matchset_threshold,
                distance_func=distance_func,
                GA_number_of_generations=GA_number_of_generations,
                GA_sigma=GA_sigma,
                GA_population_size=GA_population_size,
                matchset=matchset,
                seed=seed,
                cluster_count=cluster_count,
                unseen_matchset=unseen_matchset
            )
            results.append(result)
        
        return results
    
    def _evaluate_embedding(self, embedding, embedding_index, cluster_count, method_name,
                           matchset, seed, cfp_unseen=None, unseen_datasets_embeddings_dict=None, unseen_matchset=None):
        """
        Evaluate embedding coverage against datasets.
        
        Args:
            embedding: Embedding to evaluate
            embedding_index: Index of the embedding
            cluster_count: Number of clusters
            method_name: Name of the method
            matchset: Match set data
            seed: Random seed
            cfp_unseen: (deprecated) Use unseen_matchset
            unseen_datasets_embeddings_dict: (deprecated) Use unseen_matchset
            unseen_matchset: Combined unseen matchset array
            
        Returns:
            Tuple of results for matchset and unseen_matchset
        """
        # Backward compatibility handling
        if unseen_matchset is None:
            if unseen_datasets_embeddings_dict is not None:
                # Convert old dict format to single array (use first dataset)
                for dataset_name, embeddings in unseen_datasets_embeddings_dict.items():
                    unseen_matchset = embeddings
                    break
            elif cfp_unseen is not None:
                unseen_matchset = cfp_unseen
        
        # Test embedding against matchset with identity-level metrics
        if hasattr(self, 'matchset_labels') and self.matchset_labels is not None:
            matchset_metrics = self.coverage_calculator.calculate_identity_coverage_metrics(
                embedding, data=matchset, labels=self.matchset_labels)
            # For backward compatibility with return value
            unlockeds_for_this_cluster_matchset = None
        else:
            # Fallback to old method if labels not available
            unlockeds_for_this_cluster_matchset, matchset_avg_of_dists, matchset_count_of_locks = \
                self.coverage_calculator.master_tester(embedding, data=matchset)
            # Calculate total_identities and coverage_pct manually
            total_instances = len(matchset)
            coverage_pct = (matchset_count_of_locks / total_instances * 100.0) if total_instances > 0 else 0.0
            matchset_metrics = {
                'total_identities': 0,  # Unknown without labels
                'covered_instances_pct': coverage_pct,
                'covered_instances': matchset_count_of_locks,
                'avg_distance': matchset_avg_of_dists
            }
        
        
        # Test embedding against unseen matchset if provided
        unseen_metrics = None
        unseen_unlockeds = None
        
        if unseen_matchset is not None and len(unseen_matchset) > 0:
            if hasattr(self, 'unseen_matchset_labels') and self.unseen_matchset_labels is not None:
                unseen_metrics = self.coverage_calculator.calculate_identity_coverage_metrics(
                    embedding, data=unseen_matchset, labels=self.unseen_matchset_labels)
            else:
                # Fallback to old method
                unseen_unlockeds, unseen_avg_of_dists, unseen_count_of_locks = \
                    self.coverage_calculator.master_tester(embedding, data=unseen_matchset)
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
            emb1 = embedding.reshape(1, -1) if embedding.ndim == 1 else embedding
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
            clstr_index=embedding_index,
            clstr_count=cluster_count,
            method_name=method_name,
            seed=seed,
            ssim=-2,  # No SSIM for phase one
            unseen_metrics=unseen_metrics,
            source_face_dist=source_face_dist
        )
        
        return (unlockeds_for_this_cluster_matchset, unseen_unlockeds)
