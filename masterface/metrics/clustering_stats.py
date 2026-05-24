"""
Cluster statistics calculator for detailed analysis of attack results.
"""
import os
import numpy as np
import csv

class ClusterStatistics:
    """Calculates detailed statistics for cluster performance analysis."""
    
    def __init__(self):
        """Initialize the cluster statistics calculator."""
        pass
    
    def calculate_cluster_coverage_stats(self, phase1_results, phase2_results, 
                                       p_set_size):
        """
        Calculate coverage statistics for all clusters from both phases.
        
        Args:
            phase1_results: List of pset_unlocked from Phase 1
            phase2_results: List of pset_unlocked from Phase 2  
            p_set_size: Total size of P-set (match set)
            
        Returns:
            Dictionary with detailed statistics per cluster
        """
        cluster_count = len(phase2_results)
        stats = {}
        
        # Results are now just pset data
        phase1_pset = phase1_results
        phase2_pset = phase2_results
        
        for cluster_idx in range(cluster_count):
            cluster_stats = {}
            
            # Phase 1 statistics
            p1_matched = sum(phase1_pset[cluster_idx]) if phase1_pset[cluster_idx] else 0
            
            # Phase 2 statistics  
            p2_matched = sum(phase2_pset[cluster_idx]) if phase2_pset[cluster_idx] else 0
            
            # Calculate percentages
            p2_matched_pct = (p2_matched / p_set_size * 100) if p_set_size > 0 else 0
            
            cluster_stats = {
                'cluster_id': cluster_idx,
                'phase1_matched': p1_matched,
                'phase2_matched': p2_matched,
                'phase2_matched_pct': round(p2_matched_pct, 3)
            }
            
            stats[cluster_idx] = cluster_stats
        
        # Add overlap statistics
        overlap_stats = self.calculate_overlap_statistics(phase2_pset)
        for cluster_idx in range(cluster_count):
            stats[cluster_idx].update(overlap_stats[cluster_idx])
        
        return stats
    
    def calculate_overlap_statistics(self, phase2_pset_results):
        """
        Calculate overlap statistics between clusters.
        
        Args:
            phase2_pset_results: List of unlocked results for P-set from each cluster
            
        Returns:
            Dictionary with overlap statistics per cluster
        """
        cluster_count = len(phase2_pset_results)
        overlap_stats = {}
        
        # Convert to binary arrays for overlap calculation
        cluster_unlocked = []
        for cluster_result in phase2_pset_results:
            if cluster_result and len(cluster_result) > 0:
                cluster_unlocked.append(np.array(cluster_result, dtype=bool))
            else:
                cluster_unlocked.append(np.array([], dtype=bool))
        
        for cluster_idx in range(cluster_count):
            cluster_stats = {}
            
            if len(cluster_unlocked[cluster_idx]) == 0:
                # Handle empty cluster case
                cluster_stats['exclusive_matched'] = 0
                cluster_stats['exclusive_matched_pct'] = 0.0
                for other_idx in range(cluster_count):
                    if other_idx != cluster_idx:
                        cluster_stats[f'overlap_with_cluster_{other_idx}'] = 0
                    else:
                        # Set diagonal to -1 for empty clusters too
                        cluster_stats[f'overlap_with_cluster_{other_idx}'] = -1
                overlap_stats[cluster_idx] = cluster_stats
                continue
            
            current_cluster = cluster_unlocked[cluster_idx]
            
            # Calculate exclusive matches (only unlocked by this cluster)
            exclusive_mask = current_cluster.copy()
            for other_idx in range(cluster_count):
                if other_idx != cluster_idx and len(cluster_unlocked[other_idx]) > 0:
                    # Ensure both arrays have the same length
                    min_len = min(len(exclusive_mask), len(cluster_unlocked[other_idx]))
                    if min_len > 0:
                        exclusive_mask[:min_len] = exclusive_mask[:min_len] & ~cluster_unlocked[other_idx][:min_len]
            
            exclusive_count = np.sum(exclusive_mask)
            exclusive_pct = (exclusive_count / len(current_cluster) * 100) if len(current_cluster) > 0 else 0
            
            cluster_stats['exclusive_matched'] = exclusive_count
            cluster_stats['exclusive_matched_pct'] = round(exclusive_pct, 3)
            
            # Calculate overlaps with other clusters
            for other_idx in range(cluster_count):
                if other_idx != cluster_idx:
                    if len(cluster_unlocked[other_idx]) > 0:
                        # Calculate overlap
                        min_len = min(len(current_cluster), len(cluster_unlocked[other_idx]))
                        if min_len > 0:
                            overlap = np.sum(current_cluster[:min_len] & cluster_unlocked[other_idx][:min_len])
                        else:
                            overlap = 0
                    else:
                        overlap = 0
                    cluster_stats[f'overlap_with_cluster_{other_idx}'] = overlap
                else:
                    # Set diagonal to -1 to indicate "not applicable" (same cluster)
                    cluster_stats[f'overlap_with_cluster_{other_idx}'] = -1
            
            overlap_stats[cluster_idx] = cluster_stats
        
        return overlap_stats
    
    def save_statistics_to_csv(self, stats, results_dir, seed, cluster_count):
        """
        Save cluster statistics to CSV file.
        
        Args:
            stats: Dictionary with statistics per cluster
            results_dir: Directory to save the CSV file
            seed: Random seed used
            cluster_count: Total number of clusters
        """
        csv_filename = f'cluster_statistics_seed{seed}.csv'
        csv_filepath = os.path.join(results_dir, csv_filename)
        
        if not stats:
            print("No statistics to save")
            return
        
        # Prepare headers dynamically based on cluster count
        headers = [
            'cluster_id', 'phase1_matched', 
            'phase2_matched', 'phase2_matched_pct',
            'exclusive_matched', 'exclusive_matched_pct'
        ]
        
        # Add overlap columns for all other clusters
        for other_idx in range(cluster_count):
            headers.append(f'overlap_with_cluster_{other_idx}')
        
        # Write CSV file
        with open(csv_filepath, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            
            for cluster_idx in range(cluster_count):
                if cluster_idx in stats:
                    row_data = stats[cluster_idx].copy()
                    # Ensure all columns are present
                    for header in headers:
                        if header not in row_data:
                            row_data[header] = 0
                    writer.writerow(row_data)
        
        print(f"Cluster statistics saved to: {csv_filepath}")
    
    def print_summary_statistics(self, stats):
        """
        Print a summary of cluster statistics.
        
        Args:
            stats: Dictionary with statistics per cluster
        """
        if not stats:
            print("No statistics available")
            return
            
        print("\n=== CLUSTER STATISTICS SUMMARY ===")
        print(f"{'Cluster':<8} {'P1 Match':<8} {'P2 Match':<8} {'P2 Match%':<10} {'Exclusive':<10}")
        print("-" * 50)
        
        for cluster_idx, cluster_stats in stats.items():
            print(f"{cluster_idx:<8} {cluster_stats.get('phase1_matched', 0):<8} "
                  f"{cluster_stats.get('phase2_matched', 0):<8} {cluster_stats.get('phase2_matched_pct', 0):<10.1f} "
                  f"{cluster_stats.get('exclusive_matched', 0):<10}")
        
        print("-" * 50)
