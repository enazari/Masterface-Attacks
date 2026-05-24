"""
J-Attack Result Logger

Handles incremental saving of scaling experiment results to CSV files.
Thread-safe for parallel execution.
"""
import os
import csv
import pandas as pd
import numpy as np
import threading


class JAttackLogger:
    """
    Logs J-Attack scaling experiment results incrementally to CSV.
    """
    
    def __init__(self, result_dir):
        """
        Initialize the J-Attack logger.
        
        Args:
            result_dir: Directory to save result files
        """
        self.result_dir = result_dir
        self.results_csv_path = os.path.join(result_dir, '_jt_results.csv')
        self.summary_csv_path = os.path.join(result_dir, '_jt_summary.csv')
        self.clustering_csv_path = os.path.join(result_dir, '_jt_clustering_results.csv')
        
        # Thread lock for safe concurrent writes
        self._write_lock = threading.Lock()
        
        # Ensure directory exists
        os.makedirs(result_dir, exist_ok=True)
        
        # Initialize results CSV with headers
        self._initialize_results_csv()
        self._initialize_clustering_csv()
    
    def _initialize_results_csv(self):
        """Create results CSV file with headers."""
        with open(self.results_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'identity_count',
                'repetition',
                'coverage_percentage',
                'num_covered',
                'total_matchset_size',
                'seed'
            ])
    
    def _initialize_clustering_csv(self):
        """Create clustering results CSV file with headers."""
        with open(self.clustering_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'num_clusters',
                'identity_count',
                'repetition',
                'coverage_percentage',
                'num_covered',
                'total_matchset_size',
                'best_cluster_id',
                'best_cluster_size',
                'seed'
            ])
    
    def log_iteration_result(self, identity_count, repetition, coverage_percentage,
                            num_covered, total_matchset_size, seed):
        """
        Log a single iteration result to CSV (thread-safe).
        
        Args:
            identity_count: Number of identities in this iteration
            repetition: Repetition number (0-based)
            coverage_percentage: Coverage percentage achieved
            num_covered: Number of embeddings covered
            total_matchset_size: Total size of the matchset
            seed: Random seed used
        """
        # Use lock to ensure thread-safe writes
        with self._write_lock:
            with open(self.results_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    identity_count,
                    repetition,
                    f"{coverage_percentage:.2f}",
                    num_covered,
                    total_matchset_size,
                    seed
                ])
            
            # Print to console (also protected by lock for clean output)
            print(f"  ✓ Identity count: {identity_count}, Rep: {repetition}, "
                  f"Coverage: {coverage_percentage:.2f}%, Seed: {seed}")
    
    def log_clustering_result(self, num_clusters, identity_count, repetition, 
                              coverage_percentage, num_covered, total_matchset_size,
                              best_cluster_id, best_cluster_size, seed):
        """
        Log a clustering experiment result to CSV (thread-safe).
        
        Args:
            num_clusters: Number of clusters (k value)
            identity_count: Number of identities in this iteration
            repetition: Repetition number (0-based)
            coverage_percentage: Coverage percentage achieved
            num_covered: Number of embeddings covered
            total_matchset_size: Total size of the matchset
            best_cluster_id: Which cluster gave the best coverage (1-indexed)
            best_cluster_size: Size of the best cluster
            seed: Random seed used
        """
        # Use lock to ensure thread-safe writes
        with self._write_lock:
            with open(self.clustering_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    num_clusters,
                    identity_count,
                    repetition,
                    f"{coverage_percentage:.2f}",
                    num_covered,
                    total_matchset_size,
                    best_cluster_id,
                    best_cluster_size,
                    seed
                ])
            
            # Print to console (also protected by lock for clean output)
            print(f"    k={num_clusters}: coverage={coverage_percentage:.2f}%, "
                  f"best_cluster={best_cluster_id}/{num_clusters}, size={best_cluster_size}")
    
    def create_summary(self):
        """
        Create summary statistics CSV from all individual results.
        
        Calculates mean, std, min, max coverage for each identity count.
        """
        # Read results
        df = pd.read_csv(self.results_csv_path)
        
        # Group by identity_count and calculate statistics
        summary = df.groupby('identity_count')['coverage_percentage'].agg([
            ('mean_coverage', 'mean'),
            ('std_coverage', 'std'),
            ('min_coverage', 'min'),
            ('max_coverage', 'max'),
            ('num_trials', 'count')
        ]).reset_index()
        
        # Round to 2 decimal places
        summary['mean_coverage'] = summary['mean_coverage'].round(2)
        summary['std_coverage'] = summary['std_coverage'].round(2)
        summary['min_coverage'] = summary['min_coverage'].round(2)
        summary['max_coverage'] = summary['max_coverage'].round(2)
        
        # Save summary
        summary.to_csv(self.summary_csv_path, index=False)
        
        print(f"\n✓ Summary saved to: {self.summary_csv_path}")
        
        return summary
    
    def print_final_summary(self):
        """Print a human-readable summary of the experiment."""
        df = pd.read_csv(self.results_csv_path)
        summary = pd.read_csv(self.summary_csv_path)
        
        print("\n" + "="*80)
        print("J-ATTACK SCALING EXPERIMENT SUMMARY")
        print("="*80)
        print(f"\nTotal iterations: {len(df)}")
        print(f"Identity range: {df['identity_count'].min()} - {df['identity_count'].max()}")
        print(f"Repetitions per identity count: {df.groupby('identity_count').size().iloc[0]}")
        
        print("\nCoverage Statistics:")
        print(f"  Overall mean: {df['coverage_percentage'].mean():.2f}%")
        print(f"  Overall std:  {df['coverage_percentage'].std():.2f}%")
        print(f"  Min coverage: {df['coverage_percentage'].min():.2f}% "
              f"(identity_count={df.loc[df['coverage_percentage'].idxmin(), 'identity_count']:.0f})")
        print(f"  Max coverage: {df['coverage_percentage'].max():.2f}% "
              f"(identity_count={df.loc[df['coverage_percentage'].idxmax(), 'identity_count']:.0f})")
        
        print("\nTop 5 Identity Counts (by mean coverage):")
        top5 = summary.nlargest(5, 'mean_coverage')
        for _, row in top5.iterrows():
            print(f"  {int(row['identity_count']):3d} identities: "
                  f"{row['mean_coverage']:6.2f}% ± {row['std_coverage']:.2f}%")
        
        print("\nResults saved to:")
        print(f"  - {self.results_csv_path}")
        print(f"  - {self.summary_csv_path}")
        if os.path.exists(self.clustering_csv_path):
            print(f"  - {self.clustering_csv_path}")
        print("="*80)

