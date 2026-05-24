"""
Unified optimizer manager supporting multiple optimization algorithms.

This module provides a factory interface for creating and managing different
optimization algorithms with a consistent API.
"""
from masterface.optimization.ga import GeneticAlgorithmManager
from masterface.optimization.lmmaes import Lmmaes
from masterface.optimization.ga_problems import Weighted_PSet_NSet_LockAndDistance


class OptimizerManager:
    """
    Factory and manager for optimization algorithms.

    Provides a unified interface for initializing and running Genetic Algorithm optimization.
    """

    def __init__(self, optimizer_type="ga"):
        """
        Initialize the optimizer manager.

        Args:
            optimizer_type: str, must be "ga" (Genetic Algorithm)
        """
        assert optimizer_type == "ga", \
            f"optimizer_type must be 'ga', got '{optimizer_type}'"

        self.optimizer_type = optimizer_type
    
    def initialize_optimizer(self, matchset_cluster, matchset_data_lock_weight,
                           matchset_threshold, distance_func,
                           GA_number_of_generations, GA_sigma, GA_population_size):
        """
        Initialize a Genetic Algorithm optimizer instance.

        Args:
            matchset_cluster: Cluster from match set
            matchset_data_lock_weight: Weight for matchset data lock
            matchset_threshold: Threshold for match set
            distance_func: Distance function to use
            GA_number_of_generations: Number of generations
            GA_sigma: Sigma parameter
            GA_population_size: Population size

        Returns:
            Optimizer instance (Lmmaes)
        """
        return GeneticAlgorithmManager.GA_initialization(
            matchset_cluster=matchset_cluster,
            matchset_data_lock_weight=matchset_data_lock_weight,
            matchset_threshold=matchset_threshold,
            distance_func=distance_func,
            GA_number_of_generations=GA_number_of_generations,
            GA_sigma=GA_sigma,
            GA_population_size=GA_population_size
        )
    
    def run_iterations(self, optimizer_instance, num_iterations, result_logger,
                      cluster_index, total_clusters):
        """
        Run GA optimizer iterations with logging.

        Args:
            optimizer_instance: The GA optimizer instance (Lmmaes)
            num_iterations: Number of iterations to run
            result_logger: ResultLogger instance for logging progress (can be None to suppress logging)
            cluster_index: Current cluster index
            total_clusters: Total number of clusters

        Returns:
            The best individual found by the optimizer
        """
        return GeneticAlgorithmManager.run_ga_iterations(
            ga_instance=optimizer_instance,
            num_iterations=num_iterations,
            result_logger=result_logger,
            cluster_index=cluster_index,
            total_clusters=total_clusters
        )
