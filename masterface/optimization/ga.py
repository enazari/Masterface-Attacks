"""
Manages genetic algorithm operations for the attack.
"""
from masterface.optimization.lmmaes import Lmmaes
from masterface.optimization.ga_problems import Weighted_PSet_NSet_LockAndDistance

class GeneticAlgorithmManager:
    """Manages genetic algorithm operations for the attack."""
    
    @staticmethod
    def GA_initialization(matchset_cluster, matchset_data_lock_weight,
                        matchset_threshold,
                        distance_func, GA_number_of_generations, GA_sigma, GA_population_size):
        """
        Initialize the genetic algorithm for finding adversarial embeddings.
        
        Args:
            matchset_cluster: Cluster from match set
            matchset_data_lock_weight: Weight for matchset data lock in fitness function
            matchset_threshold: Threshold for match set
            distance_func: Distance function to use
            GA_number_of_generations: Number of generations
            GA_sigma: Sigma parameter
            GA_population_size: Population size
            
        Returns:
            Initialized genetic algorithm object
        """
        import numpy as np
        # Use simplified fitness function (N-set functionality removed)
        fitness_object = Weighted_PSet_NSet_LockAndDistance(
            p_data=matchset_cluster,
            p_data_lock_weight=matchset_data_lock_weight,
            n_data=np.array([]),  # Empty N-set for backward compatibility
            n_data_lock_weight=0,  # Zero weight
            p_n_balance_weight=1.0,  # Full weight on matchset
            threshold_for_p=matchset_threshold,
            threshold_for_n=999999,  # Very high threshold (effectively disabled)
            dist_function=distance_func
        )

        my_GA = Lmmaes(
            fit_object=fitness_object,
            number_of_generations=GA_number_of_generations,
            sigma=GA_sigma,
            popsize=GA_population_size,
            rseed=1
        )
        return my_GA
    
    @staticmethod
    def run_ga_iterations(ga_instance, num_iterations, result_logger, cluster_index, total_clusters):
        """
        Run genetic algorithm iterations with logging.
        
        Args:
            ga_instance: The genetic algorithm instance
            num_iterations: Number of iterations to run
            result_logger: ResultLogger instance for logging progress
            cluster_index: Current cluster index
            total_clusters: Total number of clusters
            
        Returns:
            The best individual found by the GA
        """
        for gen in range(ga_instance.number_of_generations):
            ga_instance.step()
            if gen % 100 == 0 and result_logger is not None:
                result_logger.GA_loss_report(
                    my_cluster=cluster_index,
                    number=gen,
                    my_sum_from_p=ga_instance.fit_object.sum_of_dist_from_p(ga_instance.best_ind),
                    my_not_crackeds_of_p=ga_instance.fit_object.count_of_p_locks(ga_instance.best_ind),
                    my_sum_from_n=ga_instance.fit_object.sum_of_dist_from_n(ga_instance.best_ind),
                    my_not_crackeds_of_n=ga_instance.fit_object.count_of_n_locks(ga_instance.best_ind),
                    pop_size=ga_instance.popsize
                )
                print(f'----Phase 1: genetic algorithm for cluster {cluster_index+1} '
                      f'of {total_clusters} completed {gen} '
                      f'of {ga_instance.number_of_generations} generations')
                
        return ga_instance.best_ind 