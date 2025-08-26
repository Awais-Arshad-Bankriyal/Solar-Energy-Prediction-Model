"""
Prediction module for Solar Energy Prediction Challenge
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config import Config
from data_loader import SolarEnergyDataLoader
from models import LSTMModel, TransformerModel, EnsembleModel, HybridModel

class SolarEnergyPredictor:
    def __init__(self, config=Config):
        self.config = config
        self.data_loader = SolarEnergyDataLoader(config)
        self.models = {}
        self.test_features = None
        self.test_data = None
        
    def load_trained_models(self, model_paths):
        """Load trained models for prediction"""
        print("Loading trained models...")
        
        for target in ['generation', 'load']:
            for model_type in ['ensemble', 'hybrid', 'lstm', 'transformer']:
                model_name = f"{model_type}_{target}"
                filepath = f"{model_paths}/{model_name}"
                
                try:
                    if model_type == 'ensemble':
                        model = EnsembleModel(self.config)
                    elif model_type == 'hybrid':
                        model = HybridModel(self.config)
                    elif model_type == 'lstm':
                        model = LSTMModel(self.config)
                    elif model_type == 'transformer':
                        model = TransformerModel(self.config)
                    
                    model.load_model(filepath)
                    self.models[model_name] = model
                    print(f"Loaded {model_name}")
                    
                except Exception as e:
                    print(f"Could not load {model_name}: {str(e)}")
                    continue
        
        print(f"Loaded {len(self.models)} models")
    
    def prepare_test_data(self):
        """Prepare test data for prediction"""
        print("Preparing test data...")
        
        # Load test data
        self.data_loader.load_data()
        
        # Prepare test features
        X_test, test_features, feature_cols = self.data_loader.prepare_test_data()
        
        # Store data
        self.X_test = X_test
        self.test_features = test_features
        self.feature_cols = feature_cols
        
        print(f"Test data prepared: X shape {X_test.shape}")
        return X_test, test_features, feature_cols
    
    def predict_single_model(self, model, X, model_name):
        """Make predictions using a single model"""
        print(f"Making predictions with {model_name}...")
        
        try:
            predictions = model.predict(X)
            print(f"  {model_name} predictions completed")
            return predictions
        except Exception as e:
            print(f"  Error with {model_name}: {str(e)}")
            return None
    
    def ensemble_predictions(self, X, target='generation'):
        """Make ensemble predictions using multiple models"""
        print(f"Making ensemble predictions for {target}...")
        
        predictions = {}
        weights = {}
        
        # Get predictions from all available models for this target
        for model_name, model in self.models.items():
            if target in model_name:
                pred = self.predict_single_model(model, X, model_name)
                if pred is not None:
                    predictions[model_name] = pred
                    
                    # Assign weights based on model type
                    if 'ensemble' in model_name:
                        weights[model_name] = 0.35
                    elif 'hybrid' in model_name:
                        weights[model_name] = 0.30
                    elif 'lstm' in model_name:
                        weights[model_name] = 0.20
                    elif 'transformer' in model_name:
                        weights[model_name] = 0.15
        
        if not predictions:
            print(f"No predictions available for {target}")
            return None
        
        # Normalize weights
        total_weight = sum(weights.values())
        weights = {k: v / total_weight for k, v in weights.items()}
        
        # Calculate weighted ensemble
        ensemble_pred = np.zeros(len(X))
        for model_name, pred in predictions.items():
            ensemble_pred += weights[model_name] * pred
        
        print(f"Ensemble prediction completed for {target}")
        return ensemble_pred
    
    def predict_all(self):
        """Make predictions for both generation and load"""
        print("Making predictions for all targets...")
        
        # Prepare test data
        self.prepare_test_data()
        
        # Make predictions
        generation_pred = self.ensemble_predictions(self.X_test, 'generation')
        load_pred = self.ensemble_predictions(self.X_test, 'load')
        
        # Store predictions
        self.predictions = {
            'generation': generation_pred,
            'load': load_pred
        }
        
        return self.predictions
    
    def create_submission_dataframe(self):
        """Create submission dataframe in the required format"""
        print("Creating submission dataframe...")
        
        if not hasattr(self, 'predictions'):
            raise ValueError("Predictions not available. Run predict_all() first.")
        
        # Get test data with original structure
        test_data = self.test_features[['test_id', 'system_id', 'timestamp']].copy()
        
        # Add predictions
        test_data['generation_W'] = self.predictions['generation']
        test_data['load_W'] = self.predictions['load']
        
        # Ensure predictions are non-negative
        test_data['generation_W'] = np.maximum(test_data['generation_W'], 0)
        test_data['load_W'] = np.maximum(test_data['load_W'], 0)
        
        # Round predictions to reasonable precision
        test_data['generation_W'] = test_data['generation_W'].round(2)
        test_data['load_W'] = test_data['load_W'].round(2)
        
        print(f"Submission dataframe created: {len(test_data)} predictions")
        return test_data
    
    def save_submission(self, filename=None):
        """Save submission to CSV file"""
        if filename is None:
            filename = self.config.SUBMISSION_FILENAME
        
        filepath = f"{self.config.PREDICTIONS_DIR}/{filename}"
        
        # Create submission dataframe
        submission_df = self.create_submission_dataframe()
        
        # Save to CSV
        submission_df.to_csv(filepath, index=False)
        print(f"Submission saved to: {filepath}")
        
        return filepath
    
    def validate_submission(self, submission_df):
        """Validate submission format and content"""
        print("Validating submission...")
        
        # Check required columns
        required_columns = ['test_id', 'system_id', 'timestamp', 'generation_W', 'load_W']
        missing_columns = [col for col in required_columns if col not in submission_df.columns]
        
        if missing_columns:
            print(f"ERROR: Missing columns: {missing_columns}")
            return False
        
        # Check data types
        if not pd.api.types.is_object_dtype(submission_df['test_id']):
            print("WARNING: test_id should be string type")
        
        if not pd.api.types.is_datetime64_any_dtype(submission_df['timestamp']):
            print("WARNING: timestamp should be datetime type")
        
        # Check for missing values
        missing_counts = submission_df[required_columns].isnull().sum()
        if missing_counts.sum() > 0:
            print(f"WARNING: Missing values found: {missing_counts.to_dict()}")
        
        # Check for negative values
        negative_generation = (submission_df['generation_W'] < 0).sum()
        negative_load = (submission_df['load_W'] < 0).sum()
        
        if negative_generation > 0:
            print(f"WARNING: {negative_generation} negative generation values found")
        
        if negative_load > 0:
            print(f"WARNING: {negative_load} negative load values found")
        
        # Check value ranges
        print(f"Generation range: {submission_df['generation_W'].min():.2f} - {submission_df['generation_W'].max():.2f}")
        print(f"Load range: {submission_df['load_W'].min():.2f} - {submission_df['load_W'].max():.2f}")
        
        print("Submission validation completed")
        return True
    
    def analyze_predictions(self):
        """Analyze prediction results"""
        print("Analyzing predictions...")
        
        if not hasattr(self, 'predictions'):
            raise ValueError("Predictions not available. Run predict_all() first.")
        
        analysis = {}
        
        for target in ['generation', 'load']:
            pred = self.predictions[target]
            
            analysis[target] = {
                'mean': np.mean(pred),
                'std': np.std(pred),
                'min': np.min(pred),
                'max': np.max(pred),
                'median': np.median(pred),
                'q25': np.percentile(pred, 25),
                'q75': np.percentile(pred, 75),
                'zero_count': np.sum(pred == 0),
                'zero_percentage': np.mean(pred == 0) * 100
            }
        
        # Print analysis
        for target, stats in analysis.items():
            print(f"\n{target.upper()} PREDICTIONS:")
            print(f"  Mean: {stats['mean']:.2f}")
            print(f"  Std: {stats['std']:.2f}")
            print(f"  Range: {stats['min']:.2f} - {stats['max']:.2f}")
            print(f"  Median: {stats['median']:.2f}")
            print(f"  Q25-Q75: {stats['q25']:.2f} - {stats['q75']:.2f}")
            print(f"  Zero values: {stats['zero_count']} ({stats['zero_percentage']:.1f}%)")
        
        return analysis
    
    def create_prediction_plots(self):
        """Create visualization plots for predictions"""
        print("Creating prediction plots...")
        
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # Create submission dataframe
        submission_df = self.create_submission_dataframe()
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Solar Energy Prediction Results', fontsize=16)
        
        # 1. Generation predictions distribution
        ax1 = axes[0, 0]
        ax1.hist(submission_df['generation_W'], bins=50, alpha=0.7, color='orange')
        ax1.set_xlabel('Generation (W)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Generation Predictions Distribution')
        ax1.grid(True, alpha=0.3)
        
        # 2. Load predictions distribution
        ax2 = axes[0, 1]
        ax2.hist(submission_df['load_W'], bins=50, alpha=0.7, color='blue')
        ax2.set_xlabel('Load (W)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Load Predictions Distribution')
        ax2.grid(True, alpha=0.3)
        
        # 3. Generation vs Load scatter plot
        ax3 = axes[1, 0]
        ax3.scatter(submission_df['generation_W'], submission_df['load_W'], alpha=0.5)
        ax3.set_xlabel('Generation (W)')
        ax3.set_ylabel('Load (W)')
        ax3.set_title('Generation vs Load Predictions')
        ax3.grid(True, alpha=0.3)
        
        # 4. Time series sample (first 1000 predictions)
        ax4 = axes[1, 1]
        sample_size = min(1000, len(submission_df))
        sample_df = submission_df.head(sample_size)
        
        ax4.plot(range(sample_size), sample_df['generation_W'], label='Generation', alpha=0.7)
        ax4.plot(range(sample_size), sample_df['load_W'], label='Load', alpha=0.7)
        ax4.set_xlabel('Sample Index')
        ax4.set_ylabel('Power (W)')
        ax4.set_title('Sample Time Series Predictions')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.config.OUTPUT_DIR}/prediction_plots.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def generate_prediction_report(self):
        """Generate a comprehensive prediction report"""
        print("Generating prediction report...")
        
        # Create submission dataframe
        submission_df = self.create_submission_dataframe()
        
        # Analyze predictions
        analysis = self.analyze_predictions()
        
        # Validate submission
        validation_result = self.validate_submission(submission_df)
        
        # Generate report
        report = []
        report.append("=" * 60)
        report.append("SOLAR ENERGY PREDICTION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Summary statistics
        report.append("PREDICTION SUMMARY:")
        report.append(f"  Total predictions: {len(submission_df)}")
        report.append(f"  Unique test IDs: {submission_df['test_id'].nunique()}")
        report.append(f"  Unique systems: {submission_df['system_id'].nunique()}")
        report.append(f"  Time range: {submission_df['timestamp'].min()} to {submission_df['timestamp'].max()}")
        report.append("")
        
        # Analysis results
        for target, stats in analysis.items():
            report.append(f"{target.upper()} PREDICTIONS:")
            report.append(f"  Mean: {stats['mean']:.2f} W")
            report.append(f"  Standard deviation: {stats['std']:.2f} W")
            report.append(f"  Range: {stats['min']:.2f} - {stats['max']:.2f} W")
            report.append(f"  Median: {stats['median']:.2f} W")
            report.append(f"  Zero values: {stats['zero_count']} ({stats['zero_percentage']:.1f}%)")
            report.append("")
        
        # Validation results
        report.append("VALIDATION RESULTS:")
        report.append(f"  Format validation: {'PASS' if validation_result else 'FAIL'}")
        report.append("")
        
        # Save report
        report_text = "\n".join(report)
        with open(f"{self.config.OUTPUT_DIR}/prediction_report.txt", 'w') as f:
            f.write(report_text)
        
        print(report_text)
        return report_text
    
    def run_complete_prediction_pipeline(self, model_paths):
        """Run the complete prediction pipeline"""
        print("Starting complete prediction pipeline...")
        
        # Load models
        self.load_trained_models(model_paths)
        
        # Make predictions
        self.predict_all()
        
        # Analyze predictions
        self.analyze_predictions()
        
        # Create plots
        self.create_prediction_plots()
        
        # Generate report
        self.generate_prediction_report()
        
        # Save submission
        submission_path = self.save_submission()
        
        print(f"\nPrediction pipeline completed!")
        print(f"Submission saved to: {submission_path}")
        
        return submission_path
