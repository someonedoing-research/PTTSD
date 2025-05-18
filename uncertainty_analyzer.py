import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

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
        
        print(f"All analyses completed. Results saved to {output_dir}")
    
    def calibration_analysis(self, output_dir="./"):
        """
        Implements calibration analysis:
        - Expected Calibration Error (ECE)
        - Calibration plots
        - Prediction interval coverage
        """
        # Create figure for all plots
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 1. Expected Calibration Error (ECE)
        # Bin data by uncertainty value
        n_bins = 10
        bin_edges = np.percentile(self.df['uncertainty'], np.linspace(0, 100, n_bins+1))
        # Fix: Add duplicates='drop' parameter to handle duplicate bin edges
        self.df['uncertainty_bin'] = pd.cut(self.df['uncertainty'], bins=bin_edges, labels=False, duplicates='drop')
        
        bin_stats = self.df.groupby('uncertainty_bin').agg({
            'uncertainty': 'mean',
            'absolute_error': 'mean'
        }).reset_index()
        
        # Calculate ECE
        ece = np.sum(np.abs(bin_stats['uncertainty'] - bin_stats['absolute_error']) * 
                    self.df.groupby('uncertainty_bin').size() / len(self.df))
        
        # Plot binned calibration
        axes[0].scatter(bin_stats['uncertainty'], bin_stats['absolute_error'])
        axes[0].plot([0, max(bin_stats['uncertainty'])], [0, max(bin_stats['uncertainty'])], 'r--')
        axes[0].set_xlabel('Predicted Uncertainty (Std Dev)')
        axes[0].set_ylabel('Mean Absolute Error')
        axes[0].set_title(f'Calibration Plot\nExpected Calibration Error = {ece:.4f}')
        axes[0].grid(True, alpha=0.3)
        
        # 2. Calibration Plot (individual points)
        axes[1].scatter(self.df['uncertainty'], self.df['absolute_error'], alpha=0.1)
        max_val = max(self.df['uncertainty'].max(), self.df['absolute_error'].max())
        axes[1].plot([0, max_val], [0, max_val], 'r--')
        axes[1].set_xlabel('Predicted Uncertainty (Std Dev)')
        axes[1].set_ylabel('Absolute Error')
        axes[1].set_title('Individual Calibration Points')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Prediction Interval Coverage
        # For various confidence levels, check coverage
        confidence_levels = [0.5, 0.68, 0.8, 0.9, 0.95, 0.99]
        coverage_rates = []
        
        for cl in confidence_levels:
            z_score = stats.norm.ppf((1 + cl) / 2)
            interval_width = z_score * self.df['uncertainty']
            covered = (self.df['absolute_error'] <= interval_width).mean()
            coverage_rates.append(covered)
        
        axes[2].plot(confidence_levels, confidence_levels, 'r--', label='Ideal')
        axes[2].plot(confidence_levels, coverage_rates, 'bo-', label='Actual')
        axes[2].set_xlabel('Expected Coverage')
        axes[2].set_ylabel('Actual Coverage')
        axes[2].set_title('Prediction Interval Coverage')
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/calibration_analysis.pdf", dpi=300)
        plt.close()
        
        # Return ECE for reporting
        return ece

    def sharpness_calibration_tradeoff(self, output_dir="./"):
        """
        Analyze sharpness-calibration trade-off:
        - Histogram of predictive standard deviations
        - Correlation between confidence and error
        - Alternative visualization for single source data
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # 1. Histogram of uncertainties
        sns.histplot(self.df['uncertainty'], bins=30, kde=True, ax=axes[0])
        axes[0].set_xlabel('Predictive Standard Deviation')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Sharpness: Distribution of Uncertainties')
        
        # 2. Correlation between confidence (1/uncertainty) and error
        self.df['confidence'] = 1 / (self.df['uncertainty'] + 1e-10)
        corr = stats.spearmanr(self.df['confidence'], self.df['absolute_error'])[0]
        
        axes[1].scatter(self.df['confidence'], self.df['absolute_error'], alpha=0.1)
        axes[1].set_xlabel('Confidence (1/σ)')
        axes[1].set_ylabel('Absolute Error')
        axes[1].set_title(f'Confidence vs Error\nSpearman Corr: {corr:.4f}')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Compare sharpness between different model versions (if available)
        if 'source' in self.df.columns and self.df['source'].nunique() > 1:
            sources = self.df['source'].unique()
            for source in sources:
                sns.kdeplot(self.df[self.df['source'] == source]['uncertainty'], 
                        label=source, ax=axes[2])
            
            axes[2].set_xlabel('Uncertainty (σ)')
            axes[2].set_ylabel('Density')
            axes[2].set_title('Sharpness Comparison Across Models')
            axes[2].legend()
        else:
            # Alternative plot: Error vs uncertainty scatter with density
            sns.histplot(
                x=self.df['uncertainty'],
                y=self.df['absolute_error'],
                bins=30,
                pthresh=0.01,
                cmap="viridis",
                ax=axes[2]
            )
            axes[2].set_xlabel('Uncertainty (σ)')
            axes[2].set_ylabel('Absolute Error')
            axes[2].set_title('Joint Distribution of Error and Uncertainty')
            
            # Add diagonal line for reference
            max_val = max(self.df['uncertainty'].max(), self.df['absolute_error'].max())
            axes[2].plot([0, max_val], [0, max_val], 'r--', alpha=0.6)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/sharpness_calibration_tradeoff.pdf", dpi=300)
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
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for participant in top_participants:
            participant_data = self.df[self.df['participant_id'] == participant].sort_values('timestep')
            ax.plot(participant_data['timestep'], participant_data['uncertainty'], 
                    label=f'Participant {participant}')
        
        ax.set_xlabel('Timestep')
        ax.set_ylabel('Uncertainty (σ)')
        ax.set_title('Uncertainty Trends Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/temporal_uncertainty.pdf", dpi=300)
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
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.kdeplot(high_uncertainties, label=f'High group (>{median_score})', ax=ax)
            sns.kdeplot(low_uncertainties, label=f'Low group (≤{median_score})', ax=ax)
            ax.set_xlabel('Uncertainty (σ)')
            ax.set_ylabel('Density')
            ax.set_title('Uncertainty Distribution by Severity Group')
            ax.legend()
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/uncertainty_by_severity.pdf", dpi=300)
            plt.close()
    
    def error_uncertainty_correlation(self, output_dir="./"):
        """
        Analyze correlation between errors and uncertainty:
        - Scatter plot of absolute errors vs. uncertainty
        - Compute correlation coefficients
        """
        pearson_corr = np.corrcoef(self.df['uncertainty'], self.df['absolute_error'])[0, 1]
        spearman_corr = stats.spearmanr(self.df['uncertainty'], self.df['absolute_error'])[0]
        
        plt.figure(figsize=(10, 8))
        plt.scatter(self.df['uncertainty'], self.df['absolute_error'], alpha=0.1)
        plt.xlabel('Predicted Uncertainty (σ)')
        plt.ylabel('Absolute Error |ŷ - y|')
        plt.title(f'Error-Uncertainty Correlation\nPearson: {pearson_corr:.4f}, Spearman: {spearman_corr:.4f}')
        plt.grid(True, alpha=0.3)
        
        # Add trend line
        m, b = np.polyfit(self.df['uncertainty'], self.df['absolute_error'], 1)
        plt.plot(sorted(self.df['uncertainty']), 
                 m * np.array(sorted(self.df['uncertainty'])) + b, 'r-')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/error_uncertainty_correlation.pdf", dpi=300)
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
        plt.figure(figsize=(10, 8))
        plt.scatter(participant_stats['uncertainty_mean'], 
                participant_stats['absolute_error_mean'], 
                alpha=0.7)
        
        plt.xlabel('Mean Participant Uncertainty')
        plt.ylabel('Mean Participant Error')
        plt.title('Participant-Level Uncertainty vs. Error')
        plt.grid(True, alpha=0.3)
        
        # Add participant IDs for a few points with high uncertainty
        top_n = 5
        high_uncertainty = participant_stats.nlargest(top_n, 'uncertainty_mean')
        
        for idx, row in high_uncertainty.iterrows():
            plt.annotate(f'ID: {idx}', 
                        (row['uncertainty_mean'], row['absolute_error_mean']),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/participant_uncertainty.pdf", dpi=300)
        plt.close()
        
        # Replace the problematic plot with a more meaningful analysis:
        # Analyze relationship between prediction variability and uncertainty
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.scatter(participant_stats['prediction_std'], 
                participant_stats['uncertainty_mean'],
                c=participant_stats['ground_truth_mean'], 
                cmap='viridis', 
                alpha=0.7)
        
        plt.colorbar(im, ax=ax, label='Mean Ground Truth')
        ax.set_xlabel('Std Dev of Predictions')
        ax.set_ylabel('Mean Uncertainty')
        ax.set_title('Prediction Variability vs. Uncertainty')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/uncertainty_vs_variability.pdf", dpi=300)
        plt.close()
        
        return participant_stats
    
    def case_studies(self, output_dir="./"):
        """
        Create detailed visualizations for example participants:
        - Plot predictions, ground truth, and uncertainty over time
        - Highlight areas of high error or uncertainty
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
        good_calibration_id = participant_metrics.nsmallest(1, 'calibration_quality').index[0]
        high_uncertainty_id = participant_metrics.nlargest(1, 'uncertainty').index[0]
        high_error_id = participant_metrics.nlargest(1, 'absolute_error').index[0]
        # Add participant with lowest error
        lowest_error_id = participant_metrics.nsmallest(1, 'absolute_error').index[0]
        
        case_ids = [good_calibration_id, high_uncertainty_id, high_error_id, lowest_error_id]
        case_titles = ['Well-Calibrated Participant', 
                    'High-Uncertainty Participant', 
                    'High-Error Participant',
                    'Best-Predicted Participant']
        
        # Continue with the existing visualization code...
        for case_id, title in zip(case_ids, case_titles):
            participant_data = self.df[self.df['participant_id'] == case_id].sort_values('timestep')
            
            if len(participant_data) < 2:
                continue  # Skip if not enough data points
                
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Plot ground truth and predictions
            ax.plot(participant_data['timestep'], participant_data['ground_truth'], 
                'o-', label='Ground Truth')
            ax.plot(participant_data['timestep'], participant_data['prediction'], 
                's-', label='Prediction')
            
            # Create uncertainty bands (mean ± std)
            ax.fill_between(participant_data['timestep'], 
                        participant_data['prediction'] - participant_data['uncertainty'],
                        participant_data['prediction'] + participant_data['uncertainty'],
                        alpha=0.3, label='Uncertainty (±1σ)')
            
            # Mark high uncertainty points
            high_uncertainty = participant_data['uncertainty'] > participant_data['uncertainty'].quantile(0.9)
            if high_uncertainty.any():
                ax.scatter(participant_data.loc[high_uncertainty, 'timestep'], 
                        participant_data.loc[high_uncertainty, 'prediction'],
                        color='red', s=100, zorder=5, marker='*', label='High Uncertainty')
            
            # Mark high error points
            high_error = participant_data['absolute_error'] > participant_data['absolute_error'].quantile(0.9)
            if high_error.any():
                ax.scatter(participant_data.loc[high_error, 'timestep'], 
                        participant_data.loc[high_error, 'prediction'],
                        color='purple', s=100, zorder=5, marker='X', label='High Error')
            
            ax.set_xlabel('Timestep')
            ax.set_ylabel('Value')
            ax.set_title(f'{title} (ID: {case_id})')
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/case_study_{case_id}.pdf", dpi=300)
            plt.close()
            
if __name__ == "__main__":
    # Load the data and run all analyses
    # analyzer = UncertaintyAnalyzer('/proj/berzelius-fschm/audio-video-analysis/training_runs/prob_lstm_20250517_180706/predictions/predictions_test.csv')
    analyzer = UncertaintyAnalyzer('/proj/berzelius-fschm/audio-video-analysis/training_runs/prob_lstm_20250517_004600/predictions/predictions_test.csv')
    
    analyzer.run_all_analyses()

    # Or run individual analyses
    ece = analyzer.calibration_analysis()
    print(f"Expected Calibration Error: {ece:.4f}")

    # For more focused analysis
    pearson, spearman = analyzer.error_uncertainty_correlation()
    print(f"Error-Uncertainty Correlation: Pearson={pearson:.4f}, Spearman={spearman:.4f}")