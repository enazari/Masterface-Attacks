"""
J-Attack Result Plotter

Creates visualization plots for scaling experiment results.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt/display issues
import matplotlib.pyplot as plt
import numpy as np
import yaml


class JAttackPlotter:
    """
    Creates plots to visualize J-Attack scaling experiment results.
    """
    
    def __init__(self, result_dir):
        """
        Initialize the J-Attack plotter.
        
        Args:
            result_dir: Directory where results are stored
        """
        self.result_dir = result_dir
        self.results_csv_path = os.path.join(result_dir, '_jt_results.csv')
        self.plot_path = os.path.join(result_dir, 'coverage_vs_identities.png')
        self.config = self._load_config()
    
    def _load_config(self):
        """
        Load configuration from the experiment's config directory.
        
        Returns:
            dict: Configuration dictionary, or None if config not found
        """
        config_path = os.path.join(self.result_dir, 'config', 'config.yaml')
        if not os.path.exists(config_path):
            print(f"Warning: Config file not found at {config_path}")
            return None
        
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            print(f"Warning: Failed to load config: {e}")
            return None
    
    def _calculate_theoretical_max(self, identity_count, instances_per_identity):
        """
        Calculate theoretical maximum coverage for a perfect face mapper.
        
        For N identities with M instances per identity (M != -1):
        - Total matchset size = N × M
        - Max coverage = M (one identity) / (N × M) = 1/N = 100/N percent
        
        Args:
            identity_count: Number of identities
            instances_per_identity: Instances per identity (-1 means all/variable)
            
        Returns:
            float: Theoretical max coverage percentage, or None if not applicable
        """
        if instances_per_identity == -1:
            return None
        return 100.0 / identity_count
    
    def create_coverage_plot(self):
        """
        Create a plot showing coverage vs. number of identities.
        
        The plot includes:
        - Line plot with markers showing mean coverage
        - Shaded area showing standard deviation
        - Grid and proper labels
        
        Returns:
            Path to the saved plot
        """
        # Read results
        df = pd.read_csv(self.results_csv_path)
        
        # Group by identity_count and calculate statistics
        grouped = df.groupby('identity_count')['coverage_percentage'].agg([
            ('mean', 'mean'),
            ('std', 'std'),
            ('min', 'min'),
            ('max', 'max')
        ]).reset_index()
        
        # Get instances_per_identity from config
        instances_per_identity = -1
        if self.config is not None:
            matchset_config = self.config.get('matchset', {})
            # Try to find the primary dataset (first enabled one)
            for dataset_name in ['lfw', 'cfp', 'casia-webface']:
                dataset_cfg = matchset_config.get(dataset_name, {})
                if dataset_cfg.get('number_of_identities', 0) != 0:
                    instances_per_identity = dataset_cfg.get('instances_per_identity', -1)
                    break
        
        # Calculate theoretical maximum coverage if applicable
        theoretical_max_values = None
        if instances_per_identity != -1:
            theoretical_max_values = [
                self._calculate_theoretical_max(identity_count, instances_per_identity)
                for identity_count in grouped['identity_count']
            ]
        
        # Create figure with high DPI for better quality
        fig, ax = plt.subplots(figsize=(12, 7), dpi=100)
        
        # Plot theoretical maximum line if applicable
        if theoretical_max_values is not None:
            ax.plot(grouped['identity_count'].values, np.array(theoretical_max_values),
                    linestyle='--', linewidth=2.5, color='red',
                    label='Theoretical Max (Perfect Mapper)', zorder=4)
        
        # Plot mean coverage line
        ax.plot(grouped['identity_count'].values, grouped['mean'].values, 
                marker='o', markersize=4, linewidth=2, 
                color='#2E86AB', label='Mean Coverage', zorder=3)
        
        # Add shaded area for standard deviation
        ax.fill_between(grouped['identity_count'].values,
                        (grouped['mean'] - grouped['std']).values,
                        (grouped['mean'] + grouped['std']).values,
                        alpha=0.3, color='#2E86AB', 
                        label='±1 Std Dev', zorder=2)
        
        # Optionally add min/max range as lighter shading
        ax.fill_between(grouped['identity_count'].values,
                        grouped['min'].values,
                        grouped['max'].values,
                        alpha=0.1, color='#2E86AB', 
                        label='Min-Max Range', zorder=1)
        
        # Customize plot
        ax.set_xlabel('Number of Identities', fontsize=13, fontweight='bold')
        ax.set_ylabel('Coverage (%)', fontsize=13, fontweight='bold')
        ax.set_title('J-Attack Scaling Experiment: Coverage vs. Identity Count', 
                     fontsize=15, fontweight='bold', pad=20)
        
        # Add grid
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Set y-axis limits with some padding (include theoretical max if present)
        y_values = [grouped['min'].min(), grouped['max'].max()]
        if theoretical_max_values is not None:
            y_values.extend([min(theoretical_max_values), max(theoretical_max_values)])
        
        y_min = max(0, min(y_values) - 5)
        y_max = min(100, max(y_values) + 5)
        ax.set_ylim(y_min, y_max)
        
        # Set x-axis to show only even identity counts
        even_identity_counts = grouped['identity_count'][grouped['identity_count'] % 2 == 0].values
        ax.set_xticks(even_identity_counts)
        
        # Format tick labels
        ax.tick_params(labelsize=11)
        
        # Add legend
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        
        # Add summary text box
        summary_text = (
            f"Identity Range: {int(grouped['identity_count'].min())}-{int(grouped['identity_count'].max())}\n"
            f"Repetitions: {len(df) // len(grouped)}"
        )
        
        # Place text box in lower right if coverage is increasing, upper right otherwise
        if grouped['mean'].iloc[-1] > grouped['mean'].iloc[0]:
            text_position = (0.02, 0.98)
            va = 'top'
        else:
            text_position = (0.02, 0.02)
            va = 'bottom'
        
        ax.text(text_position[0], text_position[1], summary_text,
                transform=ax.transAxes, fontsize=10,
                verticalalignment=va, horizontalalignment='left',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, 
                         edgecolor='gray', linewidth=1))
        
        # Tight layout to prevent label cutoff
        plt.tight_layout()
        
        # Save plot
        plt.savefig(self.plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Coverage plot saved to: {self.plot_path}")
        
        return self.plot_path
    
    def create_detailed_plot(self):
        """
        Create a more detailed plot with individual data points.
        
        Shows all individual trial results as scatter points in addition
        to the mean line and standard deviation.
        
        Returns:
            Path to the saved plot
        """
        detailed_plot_path = os.path.join(self.result_dir, 'coverage_vs_identities_detailed.png')
        
        # Read results
        df = pd.read_csv(self.results_csv_path)
        
        # Group by identity_count for statistics
        grouped = df.groupby('identity_count')['coverage_percentage'].agg([
            ('mean', 'mean'),
            ('std', 'std')
        ]).reset_index()
        
        # Get instances_per_identity from config
        instances_per_identity = -1
        if self.config is not None:
            matchset_config = self.config.get('matchset', {})
            # Try to find the primary dataset (first enabled one)
            for dataset_name in ['lfw', 'cfp', 'casia-webface']:
                dataset_cfg = matchset_config.get(dataset_name, {})
                if dataset_cfg.get('number_of_identities', 0) != 0:
                    instances_per_identity = dataset_cfg.get('instances_per_identity', -1)
                    break
        
        # Calculate theoretical maximum coverage if applicable
        theoretical_max_values = None
        if instances_per_identity != -1:
            theoretical_max_values = [
                self._calculate_theoretical_max(identity_count, instances_per_identity)
                for identity_count in grouped['identity_count']
            ]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 8), dpi=100)
        
        # Plot individual data points
        ax.scatter(df['identity_count'].values, df['coverage_percentage'].values,
                   alpha=0.3, s=20, color='#A23B72', label='Individual Trials', zorder=1)
        
        # Plot theoretical maximum line if applicable
        if theoretical_max_values is not None:
            ax.plot(grouped['identity_count'].values, np.array(theoretical_max_values),
                    linestyle='--', linewidth=2.5, color='red',
                    label='Theoretical Max (Perfect Mapper)', zorder=4)
        
        # Plot mean coverage line
        ax.plot(grouped['identity_count'].values, grouped['mean'].values,
                marker='o', markersize=6, linewidth=2.5,
                color='#2E86AB', label='Mean Coverage', zorder=3)
        
        # Add error bars for standard deviation
        ax.errorbar(grouped['identity_count'].values, grouped['mean'].values,
                    yerr=grouped['std'].values, fmt='none',
                    ecolor='#2E86AB', elinewidth=1.5, capsize=3,
                    alpha=0.6, zorder=2)
        
        # Customize plot
        ax.set_xlabel('Number of Identities', fontsize=13, fontweight='bold')
        ax.set_ylabel('Coverage (%)', fontsize=13, fontweight='bold')
        ax.set_title('J-Attack Scaling Experiment: Detailed View with All Trials',
                     fontsize=15, fontweight='bold', pad=20)
        
        # Add grid
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        
        # Set y-axis limits with padding (include theoretical max if present)
        y_values = [df['coverage_percentage'].min(), df['coverage_percentage'].max()]
        if theoretical_max_values is not None:
            y_values.extend([min(theoretical_max_values), max(theoretical_max_values)])
        
        y_min = max(0, min(y_values) - 5)
        y_max = min(100, max(y_values) + 5)
        ax.set_ylim(y_min, y_max)
        
        # Set x-axis to show only even identity counts
        even_identity_counts = grouped['identity_count'][grouped['identity_count'] % 2 == 0].values
        ax.set_xticks(even_identity_counts)
        
        # Format tick labels
        ax.tick_params(labelsize=11)
        
        # Add legend
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        
        # Tight layout
        plt.tight_layout()
        
        # Save plot
        plt.savefig(detailed_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Detailed plot saved to: {detailed_plot_path}")
        
        return detailed_plot_path

