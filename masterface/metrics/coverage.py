"""
Calculates coverage metrics for attack evaluation.
"""
import numpy as np
from collections import Counter

class CoverageCalculator:
    """Handles calculation of coverage metrics."""
    
    def __init__(self, distance_func, thresh_in_use):
        """
        Initialize the coverage calculator.
        
        Args:
            distance_func: Distance function to use
            thresh_in_use: Threshold to use for matching
        """
        self.distance_func = distance_func
        self.thresh_in_use = thresh_in_use
    
    def master_tester(self, potential_master_embedding, data):
        """
        Test if a potential master embedding unlocks faces in the data.
        
        Args:
            potential_master_embedding: Potential master embedding
            data: Data to test against
            
        Returns:
            Tuple of (opened, avg_of_dists, count_of_unlockeds)
        """
        opened = []

        if data.shape[-1] == 0:  # If data is empty
            return opened, -1, -1
            
        data = data.reshape(-1, 1, data.shape[-1])
        potential_master_embedding = potential_master_embedding.reshape(1, -1)

        # Check which faces are unlocked
        for d in data:
            if self.distance_func(d, potential_master_embedding) < self.thresh_in_use:
                opened.append(1)
            else:
                opened.append(0)

        # Calculate metrics
        my_avg_of_dists = self.avg_of_dists(potential_master_embedding, data)
        my_count_of_unlockeds = self.count_of_unlockeds(potential_master_embedding, data)
        
        return opened, my_avg_of_dists, my_count_of_unlockeds

    def avg_of_dists(self, potential_master_embedding, data):
        """
        Calculate the average distance between a potential master embedding and data.
        
        Args:
            potential_master_embedding: Potential master embedding
            data: Data to calculate distances to
            
        Returns:
            Average distance (sum of distances / number of data points)
        """
        if len(data) == 0:
            return -1  # Handle empty data case
        
        total_distance = sum(self.distance_func(potential_master_embedding, d) for d in data)
        return total_distance / len(data)

    def count_of_unlockeds(self, potential_master_embedding, data):
        """
        Count the number of faces unlocked by a potential master embedding.
        
        Args:
            potential_master_embedding: Potential master embedding
            data: Data to check
            
        Returns:
            Number of unlocked faces
        """
        return sum(self.distance_func(potential_master_embedding, d) < self.thresh_in_use for d in data)
    
    def calculate_identity_coverage_metrics(self, potential_master_embedding, data, labels):
        """
        Calculate comprehensive coverage metrics accounting for identity distribution.
        
        This provides identity-level metrics that reveal attack patterns:
        - Targeted attacks: High Gini, high full_identities_pct
        - Generalized attacks: Low Gini, high partial_identities_pct
        
        Args:
            potential_master_embedding: The master embedding to test
            data: Embeddings to test against (N, embedding_dim)
            labels: Identity labels for each embedding (N,), use -1 for unknown
            
        Returns:
            Dictionary with detailed coverage metrics:
            - covered_instances: Total number of instances covered
            - covered_instances_pct: Percentage of total instances covered
            - avg_distance: Average distance to covered embeddings
            - total_identities: Number of unique identities (excluding -1)
            - partial_identities: Number of identities with ≥1 instance covered
            - partial_identities_pct: Percentage of identities with ≥1 instance
            - full_identities: Number of identities with ALL instances covered
            - full_identities_pct: Percentage of identities fully covered
            - substantial_identities: Number of identities with ≥80% instances covered
            - substantial_identities_pct: Percentage of identities substantially covered
            - mean_coverage_pct_per_identity: Average % of instances covered per identity
            - top1_identity_instances: Max instances covered from single identity
            - top10_identities_instances: Total instances from top 10 covered identities
            - coverage_gini: Gini coefficient (0=equal, 1=concentrated)
            - weighted_coverage_pct: Instance-weighted coverage percentage
        """
        # Handle empty data
        if data.shape[0] == 0 or len(labels) == 0:
            return self._empty_metrics()
        
        # Reshape data if needed
        if len(data.shape) == 3:
            data = data.reshape(-1, data.shape[-1])
        potential_master_embedding = potential_master_embedding.reshape(1, -1)
        
        # Get basic unlocked status
        unlocked_indices = []
        distances = []
        
        for idx in range(len(data)):
            embedding = data[idx].reshape(1, -1)
            dist = self.distance_func(embedding, potential_master_embedding)
            if dist < self.thresh_in_use:
                unlocked_indices.append(idx)
                distances.append(dist)
        
        # Basic instance-level metrics
        num_covered_instances = len(unlocked_indices)
        total_instances = len(data)
        covered_instances_pct = (num_covered_instances / total_instances * 100) if total_instances > 0 else 0
        avg_distance = float(np.mean(distances)) if distances else -1.0
        
        # If no instances covered, return zeros for all metrics
        if num_covered_instances == 0:
            metrics = self._empty_metrics()
            metrics['avg_distance'] = avg_distance
            return metrics
        
        # Filter out placeholder labels (-1 for secondary images without identity info)
        valid_label_mask = labels != -1
        valid_labels = labels[valid_label_mask]
        
        # If no valid labels, return only instance-level metrics
        if len(valid_labels) == 0:
            metrics = self._empty_metrics()
            metrics['covered_instances'] = num_covered_instances
            metrics['covered_instances_pct'] = round(covered_instances_pct, 3)
            metrics['avg_distance'] = avg_distance
            return metrics
        
        # Identity-level analysis (only for valid labels)
        unique_identities = np.unique(valid_labels)
        total_identities = len(unique_identities)
        
        # Count instances per identity (in full dataset with valid labels)
        identity_instance_counts = {}
        for identity in unique_identities:
            identity_instance_counts[identity] = int(np.sum(valid_labels == identity))
        
        # Get unlocked labels (only valid ones)
        valid_unlocked_indices = [idx for idx in unlocked_indices if valid_label_mask[idx]]
        unlocked_labels = labels[valid_unlocked_indices]
        
        # Count covered instances per identity
        coverage_counts = Counter(unlocked_labels)
        
        # Identities with at least one instance covered
        covered_identities = len(coverage_counts)
        covered_identities_pct = (covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Identities fully covered (all instances unlocked)
        fully_covered_identities = sum(
            1 for identity, count in coverage_counts.items()
            if identity in identity_instance_counts and count == identity_instance_counts[identity]
        )
        fully_covered_identities_pct = (fully_covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Identities substantially covered (≥80% instances)
        substantially_covered_identities = sum(
            1 for identity, count in coverage_counts.items()
            if identity in identity_instance_counts and count >= 0.8 * identity_instance_counts[identity]
        )
        substantially_covered_identities_pct = (substantially_covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Mean coverage percentage per identity (including zeros for uncovered identities)
        coverage_percentages = []
        for identity in unique_identities:
            covered = coverage_counts.get(identity, 0)
            total = identity_instance_counts[identity]
            coverage_percentages.append(covered / total * 100)
        mean_coverage_pct_per_identity = float(np.mean(coverage_percentages)) if coverage_percentages else 0.0
        
        # Top-K identity metrics
        sorted_coverage = sorted(coverage_counts.values(), reverse=True)
        top1_identity_instances = int(sorted_coverage[0]) if len(sorted_coverage) > 0 else 0
        top10_identities_instances = int(sum(sorted_coverage[:min(10, len(sorted_coverage))]))
        
        # Gini coefficient (concentration metric)
        coverage_distribution = [coverage_counts.get(identity, 0) for identity in unique_identities]
        coverage_gini = self._calculate_gini(coverage_distribution)
        
        # Weighted coverage (inverse frequency weighting)
        weighted_coverage = sum(
            1.0 / identity_instance_counts[label]
            for label in unlocked_labels
            if label in identity_instance_counts
        )
        max_possible_weighted = sum(1.0 / count for count in identity_instance_counts.values())
        weighted_coverage_pct = (weighted_coverage / max_possible_weighted * 100) if max_possible_weighted > 0 else 0
        
        return {
            # Instance-level (backward compatibility)
            'covered_instances': num_covered_instances,
            'covered_instances_pct': round(covered_instances_pct, 3),
            'avg_distance': round(avg_distance, 4),
            
            # Identity-level
            'total_identities': total_identities,
            'partial_identities': covered_identities,
            'partial_identities_pct': round(covered_identities_pct, 3),
            'full_identities': fully_covered_identities,
            'full_identities_pct': round(fully_covered_identities_pct, 3),
            'substantial_identities': substantially_covered_identities,
            'substantial_identities_pct': round(substantially_covered_identities_pct, 3),
            
            # Distribution metrics
            'mean_coverage_pct_per_identity': round(mean_coverage_pct_per_identity, 2),
            'top1_identity_instances': top1_identity_instances,
            'top10_identities_instances': top10_identities_instances,
            'coverage_gini': round(coverage_gini, 3),
            'weighted_coverage_pct': round(weighted_coverage_pct, 3)
        }
    
    def _calculate_gini(self, distribution):
        """
        Calculate Gini coefficient for a distribution.
        
        Gini = 0: Perfectly equal (all identities have same coverage)
        Gini = 1: Maximally unequal (all coverage in one identity)
        
        Args:
            distribution: List of coverage counts per identity
            
        Returns:
            float: Gini coefficient between 0 and 1
        """
        if not distribution or sum(distribution) == 0:
            return 0.0
        
        sorted_dist = sorted(distribution)
        n = len(sorted_dist)
        cumsum = np.cumsum(sorted_dist)
        
        # Gini formula: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n+1)/n
        gini = (2 * np.sum((np.arange(1, n+1)) * sorted_dist)) / (n * cumsum[-1]) - (n + 1) / n
        return float(gini)
    
    def calculate_accumulative_identity_coverage_metrics(self, embeddings_list, data, labels):
        """
        Calculate accumulative identity-level coverage from multiple embeddings.
        Each instance is counted only once even if multiple embeddings cover it.
        
        Args:
            embeddings_list: List of embeddings (one per cluster)
            data: 2D array of target embeddings (N, embedding_dim)
            labels: 1D array of identity labels (N,)
            
        Returns:
            dict: Dictionary of accumulative coverage metrics
        """
        if len(data) == 0 or labels is None or len(embeddings_list) == 0:
            return self._empty_metrics()
        
        # Track which instances have been covered by ANY embedding
        covered_mask = np.zeros(len(data), dtype=bool)
        # Track the MINIMUM distance for each instance (best match across all embeddings)
        min_distances = np.full(len(data), np.inf)
        
        # Test each embedding and accumulate coverage
        for embedding in embeddings_list:
            embedding = np.array(embedding).reshape(1, -1)
            data_reshaped = data.reshape(-1, 1, data.shape[-1])
            
            # Check which instances this embedding covers
            for i, d in enumerate(data_reshaped):
                distance = float(self.distance_func(d, embedding))
                
                # Track minimum distance for this instance
                if distance < min_distances[i]:
                    min_distances[i] = distance
                
                # Mark as covered if below threshold
                if distance < self.thresh_in_use:
                    covered_mask[i] = True
        
        # Get indices of all covered instances (union across all embeddings)
        covered_indices = np.where(covered_mask)[0]
        
        if len(covered_indices) == 0:
            return self._empty_metrics()
        
        # Now calculate identity-level metrics based on the union of covered instances
        unlocked_labels = labels[covered_indices]
        
        # Remove placeholder labels (-1)
        unlocked_labels = unlocked_labels[unlocked_labels >= 0]
        
        if len(covered_indices) == 0:
            return self._empty_metrics()
        
        # Get valid labels (excluding placeholders)
        valid_labels = labels[labels >= 0]
        unique_identities = np.unique(valid_labels)
        total_identities = len(unique_identities)
        
        # Count instances per identity
        identity_instance_counts = Counter(valid_labels)
        
        # Count covered instances per identity
        coverage_counts = Counter(unlocked_labels)
        
        # Instance-level metrics
        num_covered_instances = len(covered_indices)
        total_instances = len(data)
        covered_instances_pct = (num_covered_instances / total_instances * 100) if total_instances > 0 else 0
        
        # Average distance: use minimum distances for covered instances only
        avg_distance = float(np.mean(min_distances[covered_indices])) if len(covered_indices) > 0 else -1.0
        
        # Identity-level metrics
        covered_identities = len(coverage_counts)
        covered_identities_pct = (covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Identities fully covered (all instances)
        fully_covered_identities = sum(
            1 for identity, count in coverage_counts.items()
            if identity in identity_instance_counts and count == identity_instance_counts[identity]
        )
        fully_covered_identities_pct = (fully_covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Identities substantially covered (≥80% instances)
        substantially_covered_identities = sum(
            1 for identity, count in coverage_counts.items()
            if identity in identity_instance_counts and count >= 0.8 * identity_instance_counts[identity]
        )
        substantially_covered_identities_pct = (substantially_covered_identities / total_identities * 100) if total_identities > 0 else 0
        
        # Mean coverage percentage per identity
        coverage_percentages = []
        for identity in unique_identities:
            covered = coverage_counts.get(identity, 0)
            total = identity_instance_counts[identity]
            coverage_percentages.append(covered / total * 100)
        mean_coverage_pct_per_identity = float(np.mean(coverage_percentages)) if coverage_percentages else 0.0
        
        # Top-K identity metrics
        sorted_coverage = sorted(coverage_counts.values(), reverse=True)
        top1_identity_instances = int(sorted_coverage[0]) if len(sorted_coverage) > 0 else 0
        top10_identities_instances = int(sum(sorted_coverage[:min(10, len(sorted_coverage))]))
        
        # Gini coefficient
        coverage_distribution = [coverage_counts.get(identity, 0) for identity in unique_identities]
        coverage_gini = self._calculate_gini(coverage_distribution)
        
        # Weighted coverage
        weighted_coverage = sum(
            1.0 / identity_instance_counts[label]
            for label in unlocked_labels
            if label in identity_instance_counts
        )
        max_possible_weighted = sum(1.0 / count for count in identity_instance_counts.values())
        weighted_coverage_pct = (weighted_coverage / max_possible_weighted * 100) if max_possible_weighted > 0 else 0
        
        return {
            # Instance-level
            'covered_instances': num_covered_instances,
            'covered_instances_pct': round(covered_instances_pct, 3),
            'avg_distance': round(avg_distance, 4),
            
            # Identity-level
            'total_identities': total_identities,
            'partial_identities': covered_identities,
            'partial_identities_pct': round(covered_identities_pct, 3),
            'full_identities': fully_covered_identities,
            'full_identities_pct': round(fully_covered_identities_pct, 3),
            'substantial_identities': substantially_covered_identities,
            'substantial_identities_pct': round(substantially_covered_identities_pct, 3),
            
            # Distribution metrics
            'mean_coverage_pct_per_identity': round(mean_coverage_pct_per_identity, 2),
            'top1_identity_instances': top1_identity_instances,
            'top10_identities_instances': top10_identities_instances,
            'coverage_gini': round(coverage_gini, 3),
            'weighted_coverage_pct': round(weighted_coverage_pct, 3)
        }
    
    def _empty_metrics(self):
        """Return empty metrics dictionary when no coverage."""
        return {
            'covered_instances': 0,
            'covered_instances_pct': 0.0,
            'avg_distance': -1.0,
            'total_identities': 0,
            'partial_identities': 0,
            'partial_identities_pct': 0.0,
            'full_identities': 0,
            'full_identities_pct': 0.0,
            'substantial_identities': 0,
            'substantial_identities_pct': 0.0,
            'mean_coverage_pct_per_identity': 0.0,
            'top1_identity_instances': 0,
            'top10_identities_instances': 0,
            'coverage_gini': 0.0,
            'weighted_coverage_pct': 0.0
        } 