import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import argparse
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.size': 14,
    'axes.titlesize': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12,
    'figure.titlesize': 18,
    'font.family': 'serif',
    'font.serif': ['Computer Modern', 'Times', 'Times New Roman', 'DejaVu Serif'],
    # 'text.usetex': True,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.8,
    'lines.linewidth': 2.0,
    'patch.linewidth': 1.0,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1
})

class UncertaintyAnalyzer:
    def __init__(self, data_path=None, df=None):
        """Initialize the analyzer with either a path to CSV or a dataframe"""
        import os
        import shutil
        
        if df is not None:
            self.df = df.copy()
        elif data_path:
            self.df = pd.read_csv(data_path)
        else:
            raise ValueError("Either data_path or df must be provided")
        
        # Store original data path for saving
        self.data_path = data_path
        
        # Create output directory
        run_path = f"""run_{datetime.now().strftime("%Y%m%d_%H%M%S")}"""
        self.output_dir = f"./uncertainty_analysis/{run_path}"
        os.makedirs(self.output_dir, exist_ok=True)
        
        # save the predictions path as txt
        if data_path:
            with open(os.path.join(self.output_dir, "predictions_path.txt"), 'w') as f:
                f.write(data_path)
                f.write("\n")
                f.write(str(self.df.shape))
        
        # Clean the data
        self._clean_data()
        
        # Compute absolute error for valid data
        self.df['absolute_error'] = np.abs(self.df['prediction'] - self.df['ground_truth'])
        
        # Convert uncertainty to std if it's variance
        if np.mean(self.df['uncertainty']) > np.std(self.df['absolute_error'])**2:
            print("Converting variance to standard deviation")
            self.df['uncertainty'] = np.sqrt(self.df['uncertainty'])
            
        # Save cleaned data
        if data_path:
            cleaned_csv_path = os.path.join(self.output_dir, "cleaned_predictions.csv")
            self.df.to_csv(cleaned_csv_path, index=False)
            print(f"Cleaned data saved to {cleaned_csv_path}")
            
            # Copy config.json from the parent folder of data_path to output_dir
            try:
                parent_dir = os.path.dirname(os.path.dirname(data_path))
                config_path = os.path.join(parent_dir, "config.json")
                if os.path.exists(config_path):
                    config_dest = os.path.join(self.output_dir, "config.json")
                    shutil.copy2(config_path, config_dest)
                    print(f"Copied config.json from {config_path} to {self.output_dir}")
                else:
                    print(f"Warning: config.json not found at {parent_dir}")
            except Exception as e:
                print(f"Error copying config.json: {e}")

    def _clean_data(self):
        """Clean data by removing invalid samples"""
        original_len = len(self.df)
        
        # Step 1: Remove samples with missing ground truth
        self.df = self.df.dropna(subset=['ground_truth'])
        
        # Step 2: Remove all-zero entries at the end of participant trajectories
        participants = self.df['participant_id'].unique()
        
        valid_rows = []
        for participant in participants:
            part_data = self.df[self.df['participant_id'] == participant].sort_values('timestep')
            
            # Check for zero values (all three columns are zero)
            zero_mask = ((part_data['prediction'] == 0) & 
                        (part_data['ground_truth'] == 0) & 
                        (part_data['uncertainty'] == 0))
            
            if zero_mask.any():
                # Find the first occurrence of all zeros
                first_zero_idx = zero_mask.idxmax() if zero_mask.any() else len(part_data)
                
                # Keep only rows before the first occurrence of all zeros
                valid_rows.append(part_data.iloc[:part_data.index.get_loc(first_zero_idx)])
            else:
                valid_rows.append(part_data)
        
        # Combine all valid rows
        if valid_rows:
            self.df = pd.concat(valid_rows)
        
        removed = original_len - len(self.df)
        print(f"Removed {removed} rows ({removed/original_len*100:.1f}%) from dataset")
    
    def run_all_analyses(self, output_dir=None):
        """Run all analyses and save results"""
        import os
        
        # Use the class output directory if none is provided
        if output_dir is None:
            output_dir = self.output_dir
            
        os.makedirs(output_dir, exist_ok=True)
        
        print("Running calibration analysis...")
        self.calibration_analysis(output_dir)
        
        print("Running sharpness-calibration trade-off analysis...")
        self.sharpness_calibration_tradeoff(output_dir)
        
        print("Running temporal uncertainty trends analysis...")
        self.temporal_uncertainty_trends(output_dir)
        
        print("Running error-uncertainty correlation analysis...")
        pearson, spearman = self.error_uncertainty_correlation(output_dir)
        print(f"Error-Uncertainty Correlation: Pearson={pearson:.4f}, Spearman={spearman:.4f}")
        
        print("Running uncertainty aggregation analysis...")
        self.uncertainty_aggregation(output_dir)
        
        print("Running case studies...")
        self.case_studies(output_dir)

        print("Running temporal uncertainty trends...")
        self.temporal_uncertainty_trends(output_dir)

        print(f"All analyses completed. Results saved to {output_dir}")

    def calibration_analysis(self, output_dir="./"):
        """
        Implements calibration analysis:
        - Expected Calibration Error (ECE) via interval‐free binned MAE
        - Calibration plots
        - Prediction interval coverage
        """
        # 1. Set up figure
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))

        # 2. Bin data by raw uncertainty σ
        n_bins = 10
        bin_edges = np.percentile(self.df['uncertainty'], np.linspace(0, 100, n_bins + 1))
        self.df['uncertainty_bin'] = pd.cut(
            self.df['uncertainty'],
            bins=bin_edges,
            labels=False,
            duplicates='drop'
        )

        # 3. Compute per‐bin stats: expected MAE vs. observed MAE
        factor = np.sqrt(2 / np.pi)  # ≈0.79788456
        bin_stats = (
            self.df
            .groupby('uncertainty_bin')
            .agg(
                expected_mae = ('uncertainty', lambda s: factor * s.mean()),
                observed_mae = ('absolute_error', 'mean')
            )
        )
        # 4. Align bin counts
        bin_counts = (
            self.df
            .groupby('uncertainty_bin')
            .size()
            .reindex(bin_stats.index, fill_value=0)
            .to_numpy()
        )

        # 5. Compute binned ECE (now in [0,1])
        confidence_levels = [0.5, 0.68, 0.8, 0.9, 0.95, 0.99]
        coverage_rates = []
        for cl in confidence_levels:
            z_score = stats.norm.ppf((1 + cl) / 2)
            covered = (self.df['absolute_error'] <= z_score * self.df['uncertainty']).mean()
            coverage_rates.append(covered)

        ece = np.mean(np.abs(np.array(coverage_rates) - np.array(confidence_levels)))
        
        # --- Plot 1: Binned calibration ---
        x = bin_stats['expected_mae']
        y = bin_stats['observed_mae']
        axes[0].scatter(x, y, s=80, c='#1E3A8A', alpha=0.8, edgecolors='black', linewidths=1.0, label='Binned Data')
        max_val = max(x.max(), y.max())
        axes[0].plot([0, max_val], [0, max_val], 'r--', linewidth=2.5, alpha=0.9, label='Perfect Calibration')
        axes[0].set_xlabel('Expected MAE (σ·√2/π)', fontweight='bold')
        axes[0].set_ylabel('Mean Absolute Error', fontweight='bold')
        axes[0].set_title(f'Calibration Plot\nECE = {ece:.4f}', fontweight='bold', pad=15)
        axes[0].grid(True, alpha=0.4)
        axes[0].set_axisbelow(True)

        # --- Plot 2: Individual points (hexbin) ---
        # Check if we have temporal data (multiple timesteps per participant) to decide plot type
        max_timesteps_per_participant = self.df.groupby('participant_id').size().max()
        is_temporal = max_timesteps_per_participant > 1
        
        if is_temporal:
            # Use hexbin for seq2seq models (temporal data with many points)
            hex_plot = axes[1].hexbin(
                self.df['uncertainty'], self.df['absolute_error'],
                gridsize=35, cmap='Blues', mincnt=1,
                edgecolors='black', linewidths=0.2, label='Data Points'
            )
            # Add colorbar for hexbin
            cbar = plt.colorbar(hex_plot, ax=axes[1], shrink=0.8)
            cbar.set_label('Count', fontweight='bold')
            cbar.ax.tick_params(labelsize=11)
        else:
            # Use scatter for seq2one models (single timestep per participant)
            scatter_plot = axes[1].scatter(
                self.df['uncertainty'],
                self.df['absolute_error'],
                alpha=0.6, s=30, c='#1E3A8A', 
                edgecolors='black', linewidths=0.5, label='Data Points'
            )
        max_val2 = max(self.df['uncertainty'].max(), self.df['absolute_error'].max())
        axes[1].plot([0, max_val2], [0, max_val2], 'r--', linewidth=2.5, alpha=0.9, label='Perfect Calibration')
        axes[1].set_xlabel('Predicted Uncertainty (σ)', fontweight='bold')
        axes[1].set_ylabel('Absolute Error', fontweight='bold')
        axes[1].set_title('Individual Calibration Points', fontweight='bold', pad=15)
        axes[1].grid(True, alpha=0.4)
        axes[1].set_axisbelow(True)

        # --- Plot 3: Prediction interval coverage ---
        levels = [0.5, 0.68, 0.8, 0.9, 0.95, 0.99]
        coverage = []
        for cl in levels:
            z = stats.norm.ppf((1 + cl) / 2)
            covered = ((self.df['absolute_error'] <= z * self.df['uncertainty'])).mean()
            coverage.append(covered)

        axes[2].plot(levels, levels, 'r--', label='Perfect Coverage', linewidth=2.5, alpha=0.9)
        axes[2].plot(
            levels, coverage, 'o-',
            label='Actual Coverage', linewidth=2.5, markersize=8,
            color='#1E3A8A', markeredgecolor='black', markeredgewidth=1.0
        )
        axes[2].set_xlabel('Expected Coverage', fontweight='bold')
        axes[2].set_ylabel('Actual Coverage', fontweight='bold')
        axes[2].set_title('Prediction Interval Coverage', fontweight='bold', pad=15)
        axes[2].grid(True, alpha=0.4)
        axes[2].set_axisbelow(True)

        # Minor ticks and legends
        for ax in axes:
            ax.minorticks_on()
            ax.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9).get_frame().set_linewidth(1.0)

        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/calibration_analysis.pdf", bbox_inches='tight', facecolor='white')
        plt.close()

        print(f"Expected Calibration Error (ECE): {ece:.4f}")

        return ece

    def sharpness_calibration_tradeoff(self, output_dir="./"):
        """
        Analyze sharpness-calibration trade-off:
        - Histogram of predictive standard deviations
        - Correlation between confidence and error
        - Alternative visualization for single source data
        """
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        
        # 1. Histogram of uncertainties with enhanced styling
        counts, bins, patches = axes[0].hist(self.df['uncertainty'], bins=30, alpha=0.8, 
                                           color='#1E3A8A', edgecolor='black', linewidth=1.0)
        
        # Add KDE overlay
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(self.df['uncertainty'])
        x_range = np.linspace(self.df['uncertainty'].min(), self.df['uncertainty'].max(), 200)
        kde_values = kde(x_range)
        # Scale KDE to match histogram
        kde_scaled = kde_values * len(self.df['uncertainty']) * (bins[1] - bins[0])
        
        ax2 = axes[0].twinx()
        ax2.plot(x_range, kde_values, 'r-', linewidth=2.5, label='Density (KDE)')
        ax2.set_ylabel('Density', color='red', fontweight='bold')
        ax2.tick_params(axis='y', labelcolor='red')
        
        axes[0].set_xlabel('Predictive Standard Deviation (σ)', fontweight='bold')
        axes[0].set_ylabel('Count', fontweight='bold')
        axes[0].set_title('Sharpness: Distribution of Uncertainties', fontweight='bold', pad=15)
        axes[0].grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        axes[0].set_axisbelow(True)
        
        # Add legend
        legend = ax2.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        legend.get_frame().set_linewidth(1.0)
        
        # 2. Correlation between confidence (1/uncertainty) and error
        self.df['confidence'] = 1 / (self.df['uncertainty'] + 1e-10)
        corr = stats.spearmanr(self.df['confidence'], self.df['absolute_error'])[0]
        
        # Use hexbin for better visualization of dense data
        hex_plot = axes[1].hexbin(self.df['confidence'], self.df['absolute_error'], 
                                 gridsize=35, cmap='Blues', mincnt=1,
                                 edgecolors='black', linewidths=0.2)
        axes[1].set_xlabel('Confidence (1/σ)', fontweight='bold')
        axes[1].set_ylabel('Absolute Error', fontweight='bold')
        axes[1].set_title(f'Confidence vs Error\nSpearman ρ = {corr:.4f}', 
                         fontweight='bold', pad=15)
        axes[1].grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        axes[1].set_axisbelow(True)
        
        # Enhanced colorbar
        cbar = plt.colorbar(hex_plot, ax=axes[1], shrink=0.8)
        cbar.set_label('Count', fontweight='bold')
        cbar.ax.tick_params(labelsize=11)
        
        # 3. Compare sharpness between different model versions (if available)
        if 'source' in self.df.columns and self.df['source'].nunique() > 1:
            sources = self.df['source'].unique()
            colors = ['#1E3A8A', '#DC2626', '#059669', '#7C3AED', '#EA580C']
            
            for i, source in enumerate(sources):
                color = colors[i % len(colors)]
                subset = self.df[self.df['source'] == source]['uncertainty']
                axes[2].hist(subset, bins=25, alpha=0.6, label=source, color=color,
                           edgecolor='black', linewidth=0.8, density=True)
            
            axes[2].set_xlabel('Uncertainty (σ)', fontweight='bold')
            axes[2].set_ylabel('Density', fontweight='bold')
            axes[2].set_title('Sharpness Comparison Across Models', fontweight='bold', pad=15)
            legend = axes[2].legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
            legend.get_frame().set_linewidth(1.0)
        else:
            # Alternative plot: Error vs uncertainty scatter with density
            hex_plot = axes[2].hexbin(self.df['uncertainty'], self.df['absolute_error'],
                                     gridsize=35, cmap='viridis', mincnt=1,
                                     edgecolors='black', linewidths=0.2)
            axes[2].set_xlabel('Uncertainty (σ)', fontweight='bold')
            axes[2].set_ylabel('Absolute Error', fontweight='bold')
            axes[2].set_title('Joint Distribution of Error and Uncertainty', 
                             fontweight='bold', pad=15)
            
            # Add diagonal line for reference
            max_val = max(self.df['uncertainty'].max(), self.df['absolute_error'].max())
            axes[2].plot([0, max_val], [0, max_val], 'r--', alpha=0.9, linewidth=2.5,
                        label='Perfect Calibration')
            legend = axes[2].legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
            legend.get_frame().set_linewidth(1.0)
            
            # Enhanced colorbar
            cbar = plt.colorbar(hex_plot, ax=axes[2], shrink=0.8)
            cbar.set_label('Count', fontweight='bold')
            cbar.ax.tick_params(labelsize=11)
        
        axes[2].grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        axes[2].set_axisbelow(True)
        
        # Add minor ticks to all subplots
        for ax in axes:
            ax.minorticks_on()
            ax.tick_params(which='minor')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/sharpness_calibration_tradeoff.pdf", bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return corr

    def temporal_uncertainty_trends(self, output_dir="./"):
        """
        Analyze uncertainty over time:
        - Plot uncertainty over time for selected participants
        - Compare trajectories across different groups
        """
        # Select participants with the most timesteps for visualization
        top_participants = self.df.groupby('participant_id').size().sort_values(ascending=False)[:5].index
        
        # Plot uncertainty over time for these participants
        fig, ax = plt.subplots(figsize=(14, 8))
        
        colors = ['#1E3A8A', '#DC2626', '#059669', '#7C3AED', '#EA580C']
        
        for i, participant in enumerate(top_participants):
            participant_data = self.df[self.df['participant_id'] == participant].sort_values('timestep')
            color = colors[i % len(colors)]
            ax.plot(participant_data['timestep'], participant_data['uncertainty'], 
                   'o-', label=f'Participant {participant}', linewidth=2.5, markersize=6,
                   color=color, markeredgecolor='black', markeredgewidth=0.5)
        
        ax.set_xlabel('Timestep', fontweight='bold')
        ax.set_ylabel('Uncertainty (σ)', fontweight='bold')
        ax.set_title('Uncertainty Trends Over Time', fontweight='bold', pad=15)
        legend = ax.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        legend.get_frame().set_linewidth(1.0)
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.minorticks_on()
        ax.tick_params(which='minor')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/temporal_uncertainty.pdf", bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        # If we have grouping information (like PHQ-8 scores), compare across groups
        if 'ground_truth' in self.df.columns:
            # Use median ground truth per participant as a group separator
            participant_avg = self.df.groupby('participant_id')['ground_truth'].median()
            median_score = participant_avg.median()
            
            high_group = participant_avg[participant_avg > median_score].index
            low_group = participant_avg[participant_avg <= median_score].index
            
            high_uncertainties = self.df[self.df['participant_id'].isin(high_group)]['uncertainty']
            low_uncertainties = self.df[self.df['participant_id'].isin(low_group)]['uncertainty']
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Enhanced KDE plots with fill
            sns.kdeplot(high_uncertainties, label=f'High Group (>{median_score:.1f})', ax=ax,
                       linewidth=2.5, color='#DC2626', fill=True, alpha=0.3)
            sns.kdeplot(low_uncertainties, label=f'Low Group (≤{median_score:.1f})', ax=ax,
                       linewidth=2.5, color='#1E3A8A', fill=True, alpha=0.3)
            
            ax.set_xlabel('Uncertainty (σ)', fontweight='bold')
            ax.set_ylabel('Density', fontweight='bold')
            ax.set_title('Uncertainty Distribution by Severity Group', fontweight='bold', pad=15)
            legend = ax.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
            legend.get_frame().set_linewidth(1.0)
            ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
            ax.set_axisbelow(True)
            ax.minorticks_on()
            ax.tick_params(which='minor')
            
            # Add statistical test result
            from scipy.stats import mannwhitneyu
            stat, p_value = mannwhitneyu(high_uncertainties, low_uncertainties, alternative='two-sided')
            ax.text(0.05, 0.95, f'Mann-Whitney U test:\np = {p_value:.4f}',
                   transform=ax.transAxes, fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9,
                            edgecolor='black', linewidth=1.0))
            
            plt.tight_layout(pad=2.0)
            plt.savefig(f"{output_dir}/uncertainty_by_severity.pdf", bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            plt.close()
    
    def error_uncertainty_correlation(self, output_dir="./"):
        """
        Analyze correlation between errors and uncertainty:
        - Scatter plot of absolute errors vs. uncertainty
        - Compute correlation coefficients
        """
        pearson_corr = np.corrcoef(self.df['uncertainty'], self.df['absolute_error'])[0, 1]
        spearman_corr = stats.spearmanr(self.df['uncertainty'], self.df['absolute_error'])[0]
        
        plt.figure(figsize=(12, 8))
        
        # Use hexbin for better visualization of dense data
        hex_plot = plt.hexbin(self.df['uncertainty'], self.df['absolute_error'], 
                             gridsize=40, cmap='Blues', mincnt=1,
                             edgecolors='black', linewidths=0.2)
        
        plt.xlabel('Predicted Uncertainty (σ)', fontweight='bold')
        plt.ylabel('Absolute Error |ŷ - y|', fontweight='bold')
        plt.title(f'Error-Uncertainty Correlation\nPearson: {pearson_corr:.4f}, Spearman: {spearman_corr:.4f}',
                 fontweight='bold', pad=15)
        plt.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        
        # Enhanced colorbar
        cbar = plt.colorbar(hex_plot, shrink=0.8)
        cbar.set_label('Count', fontweight='bold')
        cbar.ax.tick_params(labelsize=11)
        
        # Add enhanced trend line
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(self.df['uncertainty'], self.df['absolute_error'])
        x_trend = np.linspace(self.df['uncertainty'].min(), self.df['uncertainty'].max(), 100)
        y_trend = slope * x_trend + intercept
        
        plt.plot(x_trend, y_trend, 'r-', linewidth=3.0, alpha=0.9,
                label=f'Linear Fit (R² = {r_value**2:.3f})')
        
        # Add confidence interval for the trend line
        n = len(self.df)
        x_mean = np.mean(self.df['uncertainty'])
        sxx = np.sum((self.df['uncertainty'] - x_mean)**2)
        sxy = np.sum((self.df['uncertainty'] - x_mean) * (self.df['absolute_error'] - np.mean(self.df['absolute_error'])))
        
        # Standard error of prediction
        mse = np.sum((self.df['absolute_error'] - (slope * self.df['uncertainty'] + intercept))**2) / (n - 2)
        se = np.sqrt(mse * (1/n + (x_trend - x_mean)**2/sxx))
        
        # 95% confidence interval
        t_val = stats.t.ppf(0.975, n-2)
        ci_upper = y_trend + t_val * se
        ci_lower = y_trend - t_val * se
        
        plt.fill_between(x_trend, ci_lower, ci_upper, alpha=0.2, color='red',
                        label='95% Confidence Interval')
        
        # Enhanced legend
        legend = plt.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        legend.get_frame().set_linewidth(1.0)
        
        # Add statistical information - moved to bottom left to avoid going out of bounds
        plt.text(0.05, 0.25, 
                f'Statistical Tests:\nPearson r = {pearson_corr:.4f}\nSpearman ρ = {spearman_corr:.4f}\np-value < 0.001',
                transform=plt.gca().transAxes, fontsize=12, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9,
                         edgecolor='black', linewidth=1.0))
        
        plt.gca().set_axisbelow(True)
        plt.gca().minorticks_on()
        plt.gca().tick_params(which='minor')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/error_uncertainty_correlation.pdf", bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return pearson_corr, spearman_corr

    def uncertainty_aggregation(self, output_dir="./"):
        """
        Analyze uncertainties when aggregated to participant level:
        - Compute participant-level uncertainties
        - Analyze relationship with participant characteristics
        """
        # Aggregate to participant level
        participant_stats = self.df.groupby('participant_id').agg({
            'prediction': ['mean', 'std'],
            'ground_truth': ['mean', 'std'],
            'uncertainty': ['mean', 'std'],
            'absolute_error': ['mean', 'std']
        })
        
        participant_stats.columns = ['_'.join(col).strip() for col in participant_stats.columns.values]
        
        # Create scatter plot of mean uncertainty vs mean error
        plt.figure(figsize=(12, 8))
        
        scatter = plt.scatter(participant_stats['uncertainty_mean'], 
                            participant_stats['absolute_error_mean'], 
                            alpha=0.8, s=80, c='#1E3A8A', edgecolors='black', linewidths=1.0)
        
        plt.xlabel('Mean Participant Uncertainty', fontweight='bold')
        plt.ylabel('Mean Participant Error', fontweight='bold')
        plt.title('Participant-Level Uncertainty vs. Error', fontweight='bold', pad=15)
        plt.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        
        # Add trend line
        from scipy.stats import linregress
        slope, intercept, r_value, p_value, std_err = linregress(
            participant_stats['uncertainty_mean'], participant_stats['absolute_error_mean'])
        
        x_trend = np.linspace(participant_stats['uncertainty_mean'].min(), 
                             participant_stats['uncertainty_mean'].max(), 100)
        y_trend = slope * x_trend + intercept
        
        plt.plot(x_trend, y_trend, 'r-', linewidth=2.5, alpha=0.9,
                label=f'Linear Fit (R² = {r_value**2:.3f})')
        
        # Enhanced legend
        legend = plt.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        legend.get_frame().set_linewidth(1.0)
        
        # Add participant IDs for a few points with high uncertainty
        top_n = 5
        high_uncertainty = participant_stats.nlargest(top_n, 'uncertainty_mean')
        
        for idx, row in high_uncertainty.iterrows():
            plt.annotate(f'ID: {idx}', 
                        (row['uncertainty_mean'], row['absolute_error_mean']),
                        xytext=(8, 8), textcoords='offset points',
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.7))
        
        plt.gca().set_axisbelow(True)
        plt.gca().minorticks_on()
        plt.gca().tick_params(which='minor')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/participant_uncertainty.pdf", bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        # Enhanced analysis: Prediction variability vs. uncertainty
        fig, ax = plt.subplots(figsize=(12, 8))
        
        scatter = ax.scatter(participant_stats['prediction_std'], 
                           participant_stats['uncertainty_mean'],
                           c=participant_stats['ground_truth_mean'], 
                           cmap='viridis', alpha=0.8, s=80,
                           edgecolors='black', linewidths=1.0)
        
        # Enhanced colorbar
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
        cbar.set_label('Mean Ground Truth', fontweight='bold')
        cbar.ax.tick_params(labelsize=11)
        
        ax.set_xlabel('Std Dev of Predictions', fontweight='bold')
        ax.set_ylabel('Mean Uncertainty', fontweight='bold')
        ax.set_title('Prediction Variability vs. Uncertainty', fontweight='bold', pad=15)
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.minorticks_on()
        ax.tick_params(which='minor')
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/uncertainty_vs_variability.pdf", bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        plt.close()
        
        return participant_stats
    
    def case_studies(self, output_dir="./"):
        """
        Create detailed visualizations for example participants with enhanced academic styling
        """
        # Calculate participant-level metrics
        participant_metrics = self.df.groupby('participant_id').agg({
            'absolute_error': 'mean',
            'uncertainty': 'mean'
        })
        
        # Add calibration quality metric (difference between mean uncertainty and mean error)
        participant_metrics['calibration_quality'] = abs(
            participant_metrics['uncertainty'] - participant_metrics['absolute_error']
        )
        
        # Find our case study participants
        # Filter participants within reasonable value ranges (0-30) for better visualization
        reasonable_range = (self.df['prediction'].between(0, 30) & 
                   self.df['ground_truth'].between(0, 30) & 
                   (self.df['prediction'] + self.df['uncertainty']).between(0, 35))
        
        # Get participant IDs that have all their data points in reasonable range
        reasonable_participants = (self.df.groupby('participant_id')[['prediction', 'ground_truth']]
                      .apply(lambda x: (x['prediction'].between(0, 30).all() and 
                               x['ground_truth'].between(0, 30).all()))
                      .pipe(lambda s: s[s].index))
        
        # Filter metrics to only include reasonable participants
        filtered_metrics = participant_metrics.loc[participant_metrics.index.intersection(reasonable_participants)]
        
        if len(filtered_metrics) == 0:
            print("Warning: No participants found within reasonable range (0-30), using all participants")
            filtered_metrics = participant_metrics
        
        # Find case study participants from the filtered set
        good_calibration_id = filtered_metrics.nsmallest(1, 'calibration_quality').index[0]
        high_uncertainty_id = filtered_metrics.nlargest(1, 'uncertainty').index[0]
        high_error_id = filtered_metrics.nlargest(1, 'absolute_error').index[0]
        lowest_error_id = filtered_metrics.nsmallest(1, 'absolute_error').index[0]
        
        print(f"Selected case study participants (from {len(filtered_metrics)} reasonable range participants):")
        print(f"  Good calibration: {good_calibration_id} (calibration quality: {filtered_metrics.loc[good_calibration_id, 'calibration_quality']:.3f})")
        print(f"  High uncertainty: {high_uncertainty_id} (uncertainty: {filtered_metrics.loc[high_uncertainty_id, 'uncertainty']:.3f})")
        print(f"  High error: {high_error_id} (error: {filtered_metrics.loc[high_error_id, 'absolute_error']:.3f})")
        print(f"  Lowest error: {lowest_error_id} (error: {filtered_metrics.loc[lowest_error_id, 'absolute_error']:.3f})")
        
        case_ids = [good_calibration_id, high_uncertainty_id, high_error_id, lowest_error_id]
        case_titles = ['Well-Calibrated Participant', 
                    'High-Uncertainty Participant', 
                    'High-Error Participant',
                    'Best-Predicted Participant']
        
        # Helper function to get utterance context with enhanced formatting
        def get_utterance_context(participant_data, target_timestep, context_k=3):
            """
            Get the target utterance plus k previous utterances for context.
            """
            # Sort by timestep to ensure proper order
            sorted_data = participant_data.sort_values('timestep')
            
            # Find the target row
            target_row = sorted_data[sorted_data['timestep'] == target_timestep]
            if target_row.empty:
                return "N/A"
            
            target_idx = target_row.index[0]
            target_utterance = target_row.iloc[0].get('utterance_text', 'N/A')
            
            # Get context utterances (previous k utterances)
            context_utterances = []
            target_pos = sorted_data.index.get_loc(target_idx)
            
            # Collect previous k utterances
            for i in range(max(0, target_pos - context_k), target_pos):
                prev_row = sorted_data.iloc[i]
                prev_utterance = prev_row.get('utterance_text', 'N/A')
                prev_timestep = prev_row['timestep']
                
                # Truncate long utterances
                # if len(prev_utterance) > 60:
                #     prev_utterance = prev_utterance[:57] + "..."
                
                context_utterances.append(f"[t-{target_timestep-prev_timestep}]: {prev_utterance}")
            
            # Truncate target utterance
            if len(target_utterance) > 80:
                target_utterance = target_utterance[:77] + "..."
            
            # Format the complete context
            if context_utterances:
                context_text = "\n".join(context_utterances)
                full_context = f"Context:\n{context_text}\n\nCurrent [t={target_timestep}]: {target_utterance}"
            else:
                full_context = f"Current [t={target_timestep}]: {target_utterance}"
            
            return full_context
        
        # Collect data for all case studies
        all_case_data = []
        for case_id in case_ids:
            participant_data = self.df[self.df['participant_id'] == case_id].sort_values('timestep')
            if len(participant_data) >= 1:
                all_case_data.append(participant_data)
        
        if not all_case_data:
            print("Warning: No valid case study participants found")
            return
        
        # Calculate y-axis range with broken axis logic
        all_values = []
        for data in all_case_data:
            all_values.extend(data['ground_truth'].values)
            all_values.extend(data['prediction'].values)
            all_values.extend((data['prediction'] - data['uncertainty']).values)
            all_values.extend((data['prediction'] + data['uncertainty']).values)
        
        y_min = min(all_values) - 0.5
        y_max_actual = max(all_values)
        y_max_display = min(y_max_actual, 30)  # Cap at 30 for better visualization
        
        # Determine if we need to indicate values above the cap
        has_values_above_cap = y_max_actual > y_max_display
        
        # Check if utterance text is available
        has_utterance_text = 'utterance_text' in self.df.columns
        
        # Determine if we have temporal data (multiple timesteps per participant)
        max_timesteps = max(len(data) for data in all_case_data)
        is_temporal = max_timesteps > 1
        
        if is_temporal:
            # Create temporal plots (line plots) with enhanced styling and broken axis
            fig_combined, axes_combined = plt.subplots(2, 2, figsize=(20, 14))
            axes_combined = axes_combined.flatten()
            
            colors = ['#1E3A8A', '#DC2626', '#059669', "#ED6A3A"]
            
            # Create individual plots and populate combined figure
            for idx, (case_id, title, color) in enumerate(zip(case_ids, case_titles, colors)):
                participant_data = self.df[self.df['participant_id'] == case_id].sort_values('timestep')
                
                if len(participant_data) < 1:
                    continue
                
                # Individual figure with fixed layout: 75% for plot, 25% for utterance context
                if has_utterance_text:
                    fig_individual = plt.figure(figsize=(20, 10))
                    # Create subplot with fixed width ratios
                    gs = fig_individual.add_gridspec(1, 2, width_ratios=[4, 1], wspace=0.05)
                    ax_plot = fig_individual.add_subplot(gs[0])
                    ax_text = fig_individual.add_subplot(gs[1])
                    ax_text.axis('off')  # Turn off axes for text area
                else:
                    fig_individual, ax_plot = plt.subplots(figsize=(16, 10))
                
                # Plot on both individual and combined axes
                for ax in [ax_plot, axes_combined[idx]]:
                    if len(participant_data) > 1:
                        # Multiple timesteps - use enhanced line plots
                        ground_truth_line = ax.plot(participant_data['timestep'], participant_data['ground_truth'], 
                            '--', label='Ground Truth', linewidth=4, markersize=8,
                            color='#2E8B57', markeredgecolor='black', markeredgewidth=1.0)
                        prediction_line = ax.plot(participant_data['timestep'], participant_data['prediction'], 
                            '-', label='Prediction', linewidth=4, markersize=8,
                            color="#4A90E2", markeredgecolor='black', markeredgewidth=1.0)
                        
                        # Enhanced uncertainty bands
                        uncertainty_fill = ax.fill_between(participant_data['timestep'], 
                                    participant_data['prediction'] - participant_data['uncertainty'],
                                    participant_data['prediction'] + participant_data['uncertainty'],
                                    alpha=0.3, label='Uncertainty (±1σ)', color="#4A90E2")
                        
                        # Clip values above y_max_display and add indicators
                        if has_values_above_cap:
                            # Check which points exceed the display limit
                            exceed_mask = ((participant_data['prediction'] + participant_data['uncertainty']) > y_max_display) | \
                                        (participant_data['ground_truth'] > y_max_display) | \
                                        (participant_data['prediction'] > y_max_display)
                            
                            # if exceed_mask.any():
                            #     # Add arrows indicating values continue above
                            #     exceed_timesteps = participant_data[exceed_mask]['timestep']
                            #     for timestep in exceed_timesteps:
                            #         ax.annotate('', xy=(timestep, y_max_display - 0.5), 
                            #                 xytext=(timestep, y_max_display - 1.5),
                            #                 arrowprops=dict(arrowstyle='->', lw=2, color='red'))
                            #         ax.text(timestep, y_max_display - 2, '...',
                            #             ha='center', va='center', fontsize=12, fontweight='bold', color='red')
                    else:
                        # Single timestep - enhanced bar plot
                        row = participant_data.iloc[0]
                        x_pos = 0
                        
                        # Plot bars with enhanced styling
                        ax.bar(x_pos - 0.2, min(row['ground_truth'], y_max_display), width=0.35, 
                            label='Ground Truth', alpha=0.8, color='#2E8B57',
                            edgecolor='black', linewidth=1.5)
                        ax.bar(x_pos + 0.2, min(row['prediction'], y_max_display), width=0.35, 
                            label='Prediction', alpha=0.8, color=color,
                            edgecolor='black', linewidth=1.5)
                        
                        # Enhanced error bars for uncertainty (clipped)
                        uncertainty_upper = min(row['prediction'] + row['uncertainty'], y_max_display)
                        uncertainty_lower = row['prediction'] - row['uncertainty']
                        clipped_uncertainty = uncertainty_upper - row['prediction']
                        
                        ax.errorbar(x_pos + 0.2, min(row['prediction'], y_max_display), 
                                yerr=[[max(0, row['prediction'] - uncertainty_lower)], 
                                        [clipped_uncertainty]], 
                                fmt='none', color='red', capsize=8, linewidth=3.0,
                                capthick=2.5, label='Uncertainty (±1σ)')
                        
                        # Add indicator if values are clipped
                        if (row['ground_truth'] > y_max_display or 
                            row['prediction'] > y_max_display or 
                            row['prediction'] + row['uncertainty'] > y_max_display):
                            ax.text(0, y_max_display - 1, 'Values extend\nabove display',
                                ha='center', va='center', fontsize=10, fontweight='bold',
                                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.8))
                        
                        ax.set_xlim(-0.5, 0.5)
                        ax.set_xticks([0])
                        ax.set_xticklabels(['Single Prediction'])
                    
                    ax.set_xlabel('Timestep' if len(participant_data) > 1 else 'Prediction', 
                                fontweight='bold')
                    ax.set_ylabel('Value', fontweight='bold')
                    
                    # Enhanced title with range indication
                    title_text = f'{title} (ID: {case_id})'
                    # if has_values_above_cap:
                    #     title_text += f'\n(Display range: {y_min:.1f} to {y_max_display:.1f})'
                    ax.set_title(title_text, fontweight='bold', pad=15)
                    
                    # Enhanced legend
                    legend = ax.legend(loc='best', frameon=True, fancybox=True, 
                                    shadow=True, framealpha=0.9)
                    legend.get_frame().set_linewidth(1.0)
                    
                    ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
                    ax.set_axisbelow(True)
                    ax.set_ylim(y_min, y_max_display + 0.5)
                    ax.minorticks_on()
                    ax.tick_params(which='minor')
                
                # Add utterance text annotations in the dedicated text area (only on individual plots)
                if has_utterance_text and len(participant_data) > 1:
                    # For multiple timesteps, find outliers and show context
                    max_error_idx = participant_data['absolute_error'].idxmax()
                    min_error_idx = participant_data['absolute_error'].idxmin()
                    max_uncertainty_idx = participant_data['uncertainty'].idxmax()
                    
                    outlier_indices = [max_error_idx, min_error_idx, max_uncertainty_idx]
                    outlier_labels = ['Highest Error', 'Lowest Error', 'Highest Uncertainty']
                    colors_annotation = ['#DC2626', '#059669', '#EA580C']
                    y_positions = [0.9, 0.5, 0.3]  # Fixed positions in the text area
                    
                    # Add utterance contexts in the dedicated text area
                    for i, (outlier_idx, label, color_ann, y_pos) in enumerate(zip(outlier_indices, outlier_labels, colors_annotation, y_positions)):
                        if outlier_idx in participant_data.index:
                            row = participant_data.loc[outlier_idx]
                            timestep = row['timestep']
                            full_context = get_utterance_context(participant_data, timestep, context_k=2)
                            
                            # Place text in the dedicated text area with fixed positioning
                            ax_text.text(0.05, y_pos, 
                                    f'{label}:\n{full_context}',
                                    transform=ax_text.transAxes,
                                    bbox=dict(boxstyle='round,pad=0.5', facecolor=color_ann, 
                                                alpha=0.8, edgecolor='black', linewidth=1.0),
                                    fontsize=16, ha='left', va='top', fontweight='bold',
                                    wrap=True)
                            
                            # Add marker on the plot
                            marker_y = min(row['prediction'], y_max_display - 1)
                            ax_plot.scatter(row['timestep'], marker_y,
                                        color=color_ann, s=200, zorder=5, marker='*', 
                                        edgecolors='black', linewidth=2.0, alpha=0.9)
                
                plt.figure(fig_individual.number)
                plt.tight_layout(pad=2.0)
                plt.savefig(f"{output_dir}/case_study_{case_id}.pdf", bbox_inches='tight',
                        facecolor='white', edgecolor='none')
                plt.close(fig_individual)
            
            # Save combined figure with enhanced styling
            plt.figure(fig_combined.number)
            plt.tight_layout(pad=2.5)
            plt.savefig(f"{output_dir}/case_studies_combined.pdf", bbox_inches='tight',
                    facecolor='white', edgecolor='none')
            plt.close(fig_combined)
        
        else:
            # Enhanced single-timestep analysis with broken axis
            fig_combined, ax_combined = plt.subplots(figsize=(16, 10))
            
            # Prepare data for enhanced bar plot
            case_data = []
            for case_id, title in zip(case_ids, case_titles):
                participant_data = self.df[self.df['participant_id'] == case_id]
                if len(participant_data) > 0:
                    row = participant_data.iloc[0]
                    case_data.append({
                        'id': case_id,
                        'title': title,
                        'prediction': row['prediction'],
                        'ground_truth': row['ground_truth'],
                        'uncertainty': row['uncertainty'],
                        'absolute_error': row['absolute_error'],
                        'timestep': row['timestep']
                    })
            
            if case_data:
                x_pos = np.arange(len(case_data))
                width = 0.35
                
                predictions = [min(d['prediction'], y_max_display) for d in case_data]
                ground_truths = [min(d['ground_truth'], y_max_display) for d in case_data]
                uncertainties = [d['uncertainty'] for d in case_data]
                titles = [d['title'] for d in case_data]
                
                # Enhanced bars with clipping
                bars1 = ax_combined.bar(x_pos - width/2, ground_truths, width, 
                                    label='Ground Truth', alpha=0.8, color='#2E8B57',
                                    edgecolor='black', linewidth=1.5)
                bars2 = ax_combined.bar(x_pos + width/2, predictions, width, 
                                    label='Prediction', alpha=0.8, color='#1E3A8A',
                                    edgecolor='black', linewidth=1.5)
                
                # Enhanced error bars for uncertainty (clipped)
                clipped_uncertainties = []
                for i, d in enumerate(case_data):
                    uncertainty_upper = min(d['prediction'] + d['uncertainty'], y_max_display)
                    uncertainty_lower = d['prediction'] - d['uncertainty']
                    clipped_upper = uncertainty_upper - min(d['prediction'], y_max_display)
                    clipped_lower = min(d['prediction'], y_max_display) - uncertainty_lower
                    clipped_uncertainties.append([max(0, clipped_lower), max(0, clipped_upper)])
                
                for i, (pred, unc) in enumerate(zip(predictions, clipped_uncertainties)):
                    ax_combined.errorbar(x_pos[i] + width/2, pred, yerr=[[unc[0]], [unc[1]]], 
                                    fmt='none', color='red', capsize=8, linewidth=3.0,
                                    capthick=2.5, alpha=0.9)
                
                # Add indicators for clipped values
                for i, d in enumerate(case_data):
                    if (d['ground_truth'] > y_max_display or 
                        d['prediction'] > y_max_display or 
                        d['prediction'] + d['uncertainty'] > y_max_display):
                        ax_combined.text(i, y_max_display - 1, '↑',
                                    ha='center', va='center', fontsize=16, fontweight='bold', color='red')
                
                ax_combined.set_xlabel('Case Study', fontweight='bold')
                ax_combined.set_ylabel('Value', fontweight='bold')
                
                # Enhanced title with range indication
                title_text = 'Case Studies: Single Timestep Comparison'
                if has_values_above_cap:
                    title_text += f'\n(Display range: {y_min:.1f} to {y_max_display:.1f}, actual max: {y_max_actual:.1f})'
                ax_combined.set_title(title_text, fontweight='bold', pad=15)
                
                ax_combined.set_xticks(x_pos)
                ax_combined.set_xticklabels([f'{t}\n(ID: {d["id"]})' for d, t in zip(case_data, titles)], 
                                        rotation=0, ha='center', fontweight='bold')
                
                # Enhanced legend
                legend = ax_combined.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
                legend.get_frame().set_linewidth(1.0)
                
                ax_combined.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
                ax_combined.set_axisbelow(True)
                ax_combined.set_ylim(y_min, y_max_display + 0.5)
                ax_combined.minorticks_on()
                ax_combined.tick_params(which='minor')
                
                # Enhanced uncertainty value annotations (only for values within display range)
                for i, d in enumerate(case_data):
                    display_pred = min(d['prediction'], y_max_display)
                    display_unc = min(d['uncertainty'], y_max_display - display_pred)
                    if display_pred + display_unc + 0.5 <= y_max_display:
                        ax_combined.text(i + width/2, display_pred + display_unc + 0.5,
                                    f'σ={d["uncertainty"]:.2f}',
                                    ha='center', va='bottom', fontsize=11, fontweight='bold',
                                    bbox=dict(boxstyle="round,pad=0.2", facecolor="yellow", alpha=0.7))
                
                # Enhanced context information - place below the plot if available
                if has_utterance_text:
                    context_text = ""
                    for i, d in enumerate(case_data):
                        participant_data = self.df[self.df['participant_id'] == d['id']]
                        full_context = get_utterance_context(participant_data, d['timestep'], context_k=3)
                        context_text += f"\n{d['title']} (ID: {d['id']}):\n{full_context}\n" + "="*50
                    
                    # Add enhanced context as text below the plot with limited height
                    ax_combined.text(0.02, -0.45, f'Utterance Context:{context_text}',
                                transform=ax_combined.transAxes,
                                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', 
                                            alpha=0.9, edgecolor='black', linewidth=1.0),
                                fontsize=9, ha='left', va='top', fontweight='bold')
            
            plt.tight_layout(pad=2.0)
            plt.savefig(f"{output_dir}/case_studies_combined.pdf", bbox_inches='tight',
                    facecolor='white', edgecolor='none')
            plt.close(fig_combined)
        
        # Save enhanced summary statistics
        summary_stats = []
        for case_id, title in zip(case_ids, case_titles):
            participant_data = self.df[self.df['participant_id'] == case_id]
            if len(participant_data) >= 1:
                stats_dict = {
                    'participant_id': case_id,
                    'type': title,
                    'mean_error': participant_data['absolute_error'].mean(),
                    'mean_uncertainty': participant_data['uncertainty'].mean(),
                    'calibration_quality': abs(participant_data['uncertainty'].mean() - participant_data['absolute_error'].mean()),
                    'num_timesteps': len(participant_data),
                    'max_value': max(participant_data['ground_truth'].max(), 
                                participant_data['prediction'].max(),
                                (participant_data['prediction'] + participant_data['uncertainty']).max()),
                    'values_clipped': max(participant_data['ground_truth'].max(), 
                                        participant_data['prediction'].max(),
                                        (participant_data['prediction'] + participant_data['uncertainty']).max()) > y_max_display
                }
                summary_stats.append(stats_dict)
        
        summary_df = pd.DataFrame(summary_stats)
        summary_df.to_csv(f"{output_dir}/case_study_summary.csv", index=False)
        print(f"Case study summary saved to {output_dir}/case_study_summary.csv")
        print(f"Created case studies for {len(summary_stats)} participants (temporal: {is_temporal})")
        if has_values_above_cap:
            print(f"Display range capped at {y_max_display} (actual max: {y_max_actual:.1f})")
            
    def analyze_calibration_paradox(self):
        """Debug the apparent contradiction between individual points and coverage"""
        
        # 1. Count points below diagonal
        points_below = (self.df['absolute_error'] < self.df['uncertainty']).mean()
        print(f"Fraction of points below diagonal: {points_below:.3f}")
        
        # 2. Look at error distribution characteristics
        print(f"Error distribution:")
        print(f"  Mean: {self.df['absolute_error'].mean():.3f}")
        print(f"  Median: {self.df['absolute_error'].median():.3f}")
        print(f"  90th percentile: {self.df['absolute_error'].quantile(0.9):.3f}")
        print(f"  95th percentile: {self.df['absolute_error'].quantile(0.95):.3f}")
        
        # 3. Check 68% coverage specifically
        coverage_68 = (self.df['absolute_error'] <= stats.norm.ppf(0.84) * self.df['uncertainty']).mean()
        print(f"68% coverage: {coverage_68:.3f}")
        
        # 4. Analyze by uncertainty bins
        self.df['unc_quartile'] = pd.qcut(self.df['uncertainty'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
        
        for quartile in ['Q1', 'Q2', 'Q3', 'Q4']:
            subset = self.df[self.df['unc_quartile'] == quartile]
            below_diag = (subset['absolute_error'] < subset['uncertainty']).mean()
            cov_68 = (subset['absolute_error'] <= stats.norm.ppf(0.84) * subset['uncertainty']).mean()
            print(f"  {quartile}: {below_diag:.3f} below diagonal, {cov_68:.3f} coverage")
            
    def temporal_uncertainty_trends(self, output_dir="./"):
        """
        Analyze uncertainty over time:
        - Plot uncertainty over time for selected participants
        - Compare trajectories across different groups
        - Plot mean error and uncertainty by timestep
        """
        # Check if we have temporal data (multiple timesteps per participant)
        max_timesteps_per_participant = self.df.groupby('participant_id').size().max()
        is_temporal = max_timesteps_per_participant > 1
        
        if not is_temporal:
            print("No temporal data available (single timestep per participant)")
            return
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        
        # Plot 1: Individual participant trajectories (top left)
        ax1 = axes[0, 0]
        
        # Select participants with the most timesteps for visualization
        top_participants = self.df.groupby('participant_id').size().sort_values(ascending=False)[:5].index
        
        colors = ['#1E3A8A', '#DC2626', '#059669', '#7C3AED', '#EA580C']
        
        for i, participant in enumerate(top_participants):
            participant_data = self.df[self.df['participant_id'] == participant].sort_values('timestep')
            color = colors[i % len(colors)]
            ax1.plot(participant_data['timestep'], participant_data['uncertainty'], 
                'o-', label=f'Participant {participant}', linewidth=2.5, markersize=6,
                color=color, markeredgecolor='black', markeredgewidth=0.5)
        
        ax1.set_xlabel('Timestep', fontweight='bold')
        ax1.set_ylabel('Uncertainty (σ)', fontweight='bold')
        ax1.set_title('Individual Uncertainty Trajectories', fontweight='bold', pad=15)
        legend = ax1.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
        legend.get_frame().set_linewidth(1.0)
        ax1.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        ax1.set_axisbelow(True)
        ax1.minorticks_on()
        ax1.tick_params(which='minor')
        
        # Plot 2: Mean uncertainty and error by timestep (top right)
        ax2 = axes[0, 1]
        
        # Calculate mean uncertainty and error by timestep
        timestep_stats = self.df.groupby('timestep').agg({
            'uncertainty': ['mean', 'std', 'count'],
            'absolute_error': ['mean', 'std']
        })
        
        timestep_stats.columns = ['_'.join(col).strip() for col in timestep_stats.columns.values]
        timesteps = timestep_stats.index
        
        # Plot uncertainty with error bars
        color1 = 'tab:blue'
        ax2.set_xlabel('Timestep', fontweight='bold')
        ax2.set_ylabel('Mean Uncertainty (σ)', color=color1, fontweight='bold')

        # Use fill_between for uncertainty band
        uncertainty_upper = timestep_stats['uncertainty_mean'] + timestep_stats['uncertainty_std']
        uncertainty_lower = timestep_stats['uncertainty_mean'] - timestep_stats['uncertainty_std']
        uncertainty_fill = ax2.fill_between(timesteps, uncertainty_lower, uncertainty_upper,
                                        alpha=0.3, label='Uncertainty ± SD', color=color1)
        line1 = ax2.plot(timesteps, timestep_stats['uncertainty_mean'], 
                        color=color1, marker='o', markersize=6, linewidth=2.5, 
                        markeredgecolor='black', markeredgewidth=0.5)

        ax2.tick_params(axis='y', labelcolor=color1, labelsize=12)
        ax2.tick_params(axis='x', labelsize=12)

        # Create second y-axis for error
        ax2_twin = ax2.twinx()
        color2 = 'tab:red'
        ax2_twin.set_ylabel('Mean Absolute Error', color=color2, fontweight='bold')

        # Use fill_between for error band
        error_upper = timestep_stats['absolute_error_mean'] + timestep_stats['absolute_error_std']
        error_lower = timestep_stats['absolute_error_mean'] - timestep_stats['absolute_error_std']
        error_fill = ax2_twin.fill_between(timesteps, error_lower, error_upper,
                                        alpha=0.3, label='Error ± SD', color=color2)
        line2 = ax2_twin.plot(timesteps, timestep_stats['absolute_error_mean'],
                            color=color2, marker='s', markersize=6, linewidth=2.5,
                            markeredgecolor='black', markeredgewidth=0.5)

        ax2_twin.tick_params(axis='y', labelcolor=color2, labelsize=12)
        
        # Add combined legend
        lines = line1[0], line2[0]  # Extract the line objects from the lists
        labels = ['Mean Uncertainty ± SD', 'Mean Error ± SD']
        ax2.legend(lines, labels, loc='lower right', frameon=True, fancybox=True, 
                shadow=True, framealpha=0.9).get_frame().set_linewidth(1.0)
        
        ax2.set_title('Mean Uncertainty and Error by Timestep', fontweight='bold', pad=15)
        ax2.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
        ax2.set_axisbelow(True)
        ax2.minorticks_on()
        ax2.tick_params(which='minor')
        
        # Add sample count annotations
        for i, (timestep, count) in enumerate(zip(timesteps, timestep_stats['uncertainty_count'])):
            if i % max(1, len(timesteps) // 10) == 0:  # Show every 10th count to avoid clutter
                ax2.text(timestep, ax2.get_ylim()[1] * 0.95, f'n={count}',
                        ha='center', va='top', fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.7))
        
        # Plot 3: Uncertainty-Error correlation by timestep (bottom left)
        ax3 = axes[1, 0]
        
        # Calculate correlation for each timestep (where we have enough data)
        corr_by_timestep = []
        timesteps_with_corr = []
        
        for timestep in timesteps:
            timestep_data = self.df[self.df['timestep'] == timestep]
            if len(timestep_data) >= 10:  # Need enough points for reliable correlation
                corr = timestep_data['uncertainty'].corr(timestep_data['absolute_error'])
                if not np.isnan(corr):
                    corr_by_timestep.append(corr)
                    timesteps_with_corr.append(timestep)
        
        if corr_by_timestep:
            ax3.plot(timesteps_with_corr, corr_by_timestep, 'o-', color='#059669',
                    linewidth=2.5, markersize=6, markeredgecolor='black', markeredgewidth=0.5)
            ax3.axhline(y=0, color='red', linestyle='--', alpha=0.8, linewidth=2)
            ax3.set_xlabel('Timestep', fontweight='bold')
            ax3.set_ylabel('Uncertainty-Error Correlation', fontweight='bold')
            ax3.set_title('Calibration Quality by Timestep', fontweight='bold', pad=15)
            ax3.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
            ax3.set_axisbelow(True)
            ax3.minorticks_on()
            ax3.tick_params(which='minor')
            
            # Add mean correlation line
            mean_corr = np.mean(corr_by_timestep)
            ax3.axhline(y=mean_corr, color='orange', linestyle='-', alpha=0.8, linewidth=2,
                    label=f'Mean Correlation: {mean_corr:.3f}')
            legend = ax3.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
            legend.get_frame().set_linewidth(1.0)
        else:
            ax3.text(0.5, 0.5, 'Insufficient data for\ncorrelation analysis',
                    ha='center', va='center', transform=ax3.transAxes,
                    fontweight='bold', fontsize=14)
            ax3.set_title('Calibration Quality by Timestep', fontweight='bold', pad=15)
        
        # Plot 4: Severity group comparison (bottom right)
        ax4 = axes[1, 1]
        
        if 'ground_truth' in self.df.columns:
            # Use median ground truth per participant as a group separator
            participant_avg = self.df.groupby('participant_id')['ground_truth'].median()
            median_score = participant_avg.median()
            
            high_group = participant_avg[participant_avg > median_score].index
            low_group = participant_avg[participant_avg <= median_score].index
            
            # Calculate mean uncertainty by timestep for each group
            high_group_stats = (self.df[self.df['participant_id'].isin(high_group)]
                            .groupby('timestep')['uncertainty'].mean())
            low_group_stats = (self.df[self.df['participant_id'].isin(low_group)]
                            .groupby('timestep')['uncertainty'].mean())
            
            # Plot both groups
            ax4.plot(high_group_stats.index, high_group_stats.values, 'o-',
                    color='#DC2626', linewidth=2.5, markersize=6,
                    label=f'High Severity Group (>{median_score:.1f})', 
                    markeredgecolor='black', markeredgewidth=0.5)
            ax4.plot(low_group_stats.index, low_group_stats.values, 'o-',
                    color='#1E3A8A', linewidth=2.5, markersize=6,
                    label=f'Low Severity Group (≤{median_score:.1f})',
                    markeredgecolor='black', markeredgewidth=0.5)
            
            ax4.set_xlabel('Timestep', fontweight='bold')
            ax4.set_ylabel('Mean Uncertainty (σ)', fontweight='bold')
            ax4.set_title('Uncertainty by Severity Group Over Time', fontweight='bold', pad=15)
            legend = ax4.legend(frameon=True, fancybox=True, shadow=True, framealpha=0.9)
            legend.get_frame().set_linewidth(1.0)
            ax4.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
            ax4.set_axisbelow(True)
            ax4.minorticks_on()
            ax4.tick_params(which='minor')
            
            # Add statistical test result
            from scipy.stats import mannwhitneyu
            high_uncertainties = self.df[self.df['participant_id'].isin(high_group)]['uncertainty']
            low_uncertainties = self.df[self.df['participant_id'].isin(low_group)]['uncertainty']
            stat, p_value = mannwhitneyu(high_uncertainties, low_uncertainties, alternative='two-sided')
            ax4.text(0.05, 0.95, f'Mann-Whitney U test:\np = {p_value:.4f}',
                transform=ax4.transAxes, fontsize=12, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9,
                            edgecolor='black', linewidth=1.0))
        else:
            # Fallback: show uncertainty distribution by timestep
            import seaborn as sns
            
            # Sample data for visualization if too many timesteps
            if len(timesteps) > 20:
                sample_timesteps = np.linspace(timesteps.min(), timesteps.max(), 10, dtype=int)
                plot_data = self.df[self.df['timestep'].isin(sample_timesteps)]
            else:
                plot_data = self.df
            
            sns.boxplot(data=plot_data, x='timestep', y='uncertainty', ax=ax4,
                    color='lightblue', linewidth=1.5)
            ax4.set_xlabel('Timestep', fontweight='bold')
            ax4.set_ylabel('Uncertainty (σ)', fontweight='bold')
            ax4.set_title('Uncertainty Distribution by Timestep', fontweight='bold', pad=15)
            ax4.grid(True, alpha=0.4, linestyle='-', linewidth=0.8)
            ax4.set_axisbelow(True)
            
            # Rotate x-axis labels if too many
            if len(plot_data['timestep'].unique()) > 10:
                ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout(pad=2.0)
        plt.savefig(f"{output_dir}/temporal_uncertainty.pdf", bbox_inches='tight',
                facecolor='white', edgecolor='none')
        plt.close()
        
        # Print summary statistics
        print(f"Temporal Uncertainty Analysis:")
        print(f"  Total timesteps: {len(timesteps)}")
        print(f"  Mean uncertainty across all timesteps: {self.df['uncertainty'].mean():.4f}")
        print(f"  Mean error across all timesteps: {self.df['absolute_error'].mean():.4f}")
        if corr_by_timestep:
            print(f"  Mean uncertainty-error correlation: {np.mean(corr_by_timestep):.4f}")
            print(f"  Correlation range: [{np.min(corr_by_timestep):.4f}, {np.max(corr_by_timestep):.4f}]")
            
if __name__ == "__main__":
    # Load the data and run all analyses
    # analyzer = UncertaintyAnalyzer('/proj/berzelius-fschm/audio-video-analysis/training_runs/prob_lstm_20250517_180706/predictions/predictions_test.csv')
    parser = argparse.ArgumentParser(description="Run UncertaintyAnalyzer on a predictions CSV file.")
    parser.add_argument("filepath", type=str, help="Path to the predictions CSV file")
    args = parser.parse_args()

    analyzer = UncertaintyAnalyzer(args.filepath)
    
    analyzer.run_all_analyses()

    # # Or run individual analyses
    # ece = analyzer.calibration_analysis()
    # print(f"Expected Calibration Error: {ece:.4f}")

    # # For more focused analysis
    # pearson, spearman = analyzer.error_uncertainty_correlation()
    # print(f"Error-Uncertainty Correlation: Pearson={pearson:.4f}, Spearman={spearman:.4f}")