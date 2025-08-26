"""
Model trainer for Solar Energy Prediction Challenge
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import optuna
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import Config
from data_loader import SolarEnergyDataLoader
from models import LSTMModel, TransformerModel, EnsembleModel, HybridModel

class SolarEnergyTrainer:
    def __init__(self, config=Config):
        self.config = config
        self.data_loader = SolarEnergyDataLoader(config)
        self.models = {}
        self.results = {}
        
    def load_and_prepare_data(self):
        """Load and prepare data for training"""
        print("Loading and preparing data...")
        
        # Load data
        self.data_loader.load_data()
        
        # Prepare training data
        X, y_generation, y_load, feature_cols = self.data_loader.prepare_training_data()
        
        # Store data
        self.X = X
        self.y_generation = y_generation
        self.y_load = y_load
        self.feature_cols = feature_cols
        
        print(f"Data prepared: X shape {X.shape}, features: {len(feature_cols)}")
        return X, y_generation, y_load, feature_cols
    
    def train_single_model(self, model_name, model_class, target='generation'):
        """Train a single model"""
        print(f"\nTraining {model_name} for {target} prediction...")
        
        # Select target
        y = self.y_generation if target == 'generation' else self.y_load
        
        # Initialize model
        if model_name == 'lstm':
            model = model_class(self.config)
        elif model_name == 'transformer':
            model = model_class(self.config)
        else:
            model = model_class(self.config)
        
        # Train model
        history = model.fit(self.X, y)
        
        # Store model
        self.models[f"{model_name}_{target}"] = model
        
        return model, history
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """Evaluate a single model"""
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100
        
        results = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'predictions': y_pred
        }
        
        print(f"{model_name} Results:")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²: {r2:.4f}")
        print(f"  MAPE: {mape:.2f}%")
        
        return results
    
    def cross_validate_model(self, model_class, target='generation', cv_folds=5):
        """Perform time series cross-validation"""
        print(f"\nPerforming {cv_folds}-fold cross-validation for {target}...")
        
        # Select target
        y = self.y_generation if target == 'generation' else self.y_load
        
        # Time series split
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        cv_scores = []
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(self.X)):
            print(f"  Fold {fold + 1}/{cv_folds}")
            
            # Split data
            X_train, X_val = self.X.iloc[train_idx], self.X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Initialize and train model
            model = model_class(self.config)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            mae = mean_absolute_error(y_val, y_pred)
            cv_scores.append(mae)
            
            fold_results.append({
                'fold': fold + 1,
                'mae': mae,
                'predictions': y_pred,
                'actual': y_val.values
            })
            
            print(f"    MAE: {mae:.4f}")
        
        # Calculate overall CV results
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        
        print(f"\nCross-validation results:")
        print(f"  Mean MAE: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"  Individual scores: {[f'{score:.4f}' for score in cv_scores]}")
        
        return {
            'cv_mean': cv_mean,
            'cv_std': cv_std,
            'cv_scores': cv_scores,
            'fold_results': fold_results
        }
    
    def train_all_models(self):
        """Train all models for both generation and load prediction"""
        print("Training all models...")
        
        # Load and prepare data
        self.load_and_prepare_data()
        
        # Define models to train
        model_configs = [
            ('ensemble', EnsembleModel),
            ('hybrid', HybridModel),
            ('lstm', LSTMModel),
            ('transformer', TransformerModel)
        ]
        
        # Train models for both targets
        for target in ['generation', 'load']:
            print(f"\n{'='*50}")
            print(f"Training models for {target} prediction")
            print(f"{'='*50}")
            
            for model_name, model_class in model_configs:
                try:
                    # Train model
                    model, history = self.train_single_model(model_name, model_class, target)
                    
                    # Cross-validate
                    cv_results = self.cross_validate_model(model_class, target)
                    
                    # Store results
                    self.results[f"{model_name}_{target}"] = {
                        'model': model,
                        'cv_results': cv_results,
                        'history': history
                    }
                    
                except Exception as e:
                    print(f"Error training {model_name} for {target}: {str(e)}")
                    continue
        
        return self.results
    
    def find_best_model(self):
        """Find the best performing model based on cross-validation"""
        print("\nFinding best model...")
        
        if not self.results:
            print("No models were successfully trained. Cannot find best model.")
            return {}
        
        best_models = {}
        
        for target in ['generation', 'load']:
            best_score = float('inf')
            best_model_name = None
            
            for model_name in self.results.keys():
                if target in model_name:
                    cv_mean = self.results[model_name]['cv_results']['cv_mean']
                    if cv_mean < best_score:
                        best_score = cv_mean
                        best_model_name = model_name
            
            if best_model_name is not None:
                best_models[target] = {
                    'model_name': best_model_name,
                    'cv_score': best_score,
                    'model': self.results[best_model_name]['model']
                }
                print(f"Best {target} model: {best_model_name} (MAE: {best_score:.4f})")
            else:
                print(f"No successful models found for {target}")
        
        return best_models
    
    def hyperparameter_optimization(self, model_class, target='generation', n_trials=50):
        """Optimize hyperparameters using Optuna"""
        print(f"\nOptimizing hyperparameters for {target}...")
        
        # Select target
        y = self.y_generation if target == 'generation' else self.y_load
        
        def objective(trial):
            # Define hyperparameter search space
            if model_class == EnsembleModel:
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                    'max_depth': trial.suggest_int('max_depth', 5, 15),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3)
                }
            elif model_class in [LSTMModel, TransformerModel]:
                params = {
                    'lstm_units': trial.suggest_int('lstm_units', 64, 256),
                    'dense_units': trial.suggest_categorical('dense_units', 
                                                           [[128, 64, 32], [256, 128, 64], [512, 256, 128]]),
                    'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
                    'learning_rate': trial.suggest_float('learning_rate', 0.0001, 0.01)
                }
            
            # Time series cross-validation
            tscv = TimeSeriesSplit(n_splits=3)
            scores = []
            
            for train_idx, val_idx in tscv.split(self.X):
                X_train, X_val = self.X.iloc[train_idx], self.X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
                
                # Initialize model with trial parameters
                if model_class == EnsembleModel:
                    model = model_class(self.config)
                    # Update config with trial parameters
                    model.config.N_ESTIMATORS = params['n_estimators']
                    model.config.MAX_DEPTH = params['max_depth']
                    model.config.LEARNING_RATE_GBM = params['learning_rate']
                else:
                    model = model_class(self.config)
                    # Update config with trial parameters
                    model.config.LSTM_UNITS = params['lstm_units']
                    model.config.DENSE_UNITS = params['dense_units']
                    model.config.DROPOUT_RATE = params['dropout_rate']
                    model.config.LEARNING_RATE = params['learning_rate']
                
                # Train and evaluate
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                mae = mean_absolute_error(y_val, y_pred)
                scores.append(mae)
            
            return np.mean(scores)
        
        # Create study
        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=n_trials)
        
        print(f"Best trial: {study.best_trial.value:.4f}")
        print(f"Best parameters: {study.best_trial.params}")
        
        return study.best_trial.params
    
    def plot_results(self):
        """Plot training results and model comparisons"""
        print("\nGenerating plots...")
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Solar Energy Prediction Model Results', fontsize=16)
        
        # 1. Model comparison (MAE)
        ax1 = axes[0, 0]
        model_names = []
        generation_scores = []
        load_scores = []
        
        for model_name in self.results.keys():
            if 'generation' in model_name:
                base_name = model_name.replace('_generation', '')
                model_names.append(base_name)
                generation_scores.append(self.results[model_name]['cv_results']['cv_mean'])
        
        for model_name in self.results.keys():
            if 'load' in model_name:
                load_scores.append(self.results[model_name]['cv_results']['cv_mean'])
        
        x = np.arange(len(model_names))
        width = 0.35
        
        ax1.bar(x - width/2, generation_scores, width, label='Generation', alpha=0.8)
        ax1.bar(x + width/2, load_scores, width, label='Load', alpha=0.8)
        ax1.set_xlabel('Models')
        ax1.set_ylabel('MAE')
        ax1.set_title('Model Performance Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Cross-validation scores
        ax2 = axes[0, 1]
        for model_name in self.results.keys():
            if 'generation' in model_name:
                cv_scores = self.results[model_name]['cv_results']['cv_scores']
                ax2.plot(range(1, len(cv_scores) + 1), cv_scores, 
                        marker='o', label=model_name.replace('_generation', ''))
        
        ax2.set_xlabel('Fold')
        ax2.set_ylabel('MAE')
        ax2.set_title('Cross-validation Scores (Generation)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Training history (for deep learning models)
        ax3 = axes[1, 0]
        for model_name in self.results.keys():
            if 'lstm' in model_name and 'history' in self.results[model_name]:
                history = self.results[model_name]['history']
                if hasattr(history, 'history'):
                    ax3.plot(history.history['loss'], label=f"{model_name} - Loss")
                    ax3.plot(history.history['val_loss'], label=f"{model_name} - Val Loss")
        
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.set_title('Training History')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature importance (for ensemble models)
        ax4 = axes[1, 1]
        for model_name in self.results.keys():
            if 'ensemble' in model_name and 'model' in self.results[model_name]:
                model = self.results[model_name]['model']
                if hasattr(model, 'models') and 'random_forest' in model.models:
                    rf_model = model.models['random_forest']
                    if hasattr(rf_model, 'feature_importances_'):
                        importances = rf_model.feature_importances_
                        indices = np.argsort(importances)[-10:]  # Top 10 features
                        
                        ax4.barh(range(len(indices)), importances[indices])
                        ax4.set_yticks(range(len(indices)))
                        ax4.set_yticklabels([self.feature_cols[i] for i in indices])
                        ax4.set_xlabel('Feature Importance')
                        ax4.set_title('Top 10 Feature Importances')
                        break
        
        plt.tight_layout()
        plt.savefig(f"{self.config.OUTPUT_DIR}/model_results.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def save_models(self):
        """Save all trained models"""
        print("\nSaving models...")
        
        for model_name, result in self.results.items():
            model = result['model']
            filepath = f"{self.config.MODELS_DIR}/{model_name}"
            model.save_model(filepath)
            print(f"Saved {model_name}")
    
    def load_models(self):
        """Load all saved models"""
        print("\nLoading models...")
        
        for model_name in self.results.keys():
            filepath = f"{self.config.MODELS_DIR}/{model_name}"
            model = self.results[model_name]['model']
            model.load_model(filepath)
            print(f"Loaded {model_name}")
    
    def generate_report(self):
        """Generate a comprehensive training report"""
        print("\nGenerating training report...")
        
        report = []
        report.append("=" * 60)
        report.append("SOLAR ENERGY PREDICTION MODEL TRAINING REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Data summary
        report.append("DATA SUMMARY:")
        report.append(f"  Training samples: {len(self.X)}")
        report.append(f"  Features: {len(self.feature_cols)}")
        report.append(f"  Generation range: {self.y_generation.min():.2f} - {self.y_generation.max():.2f}")
        report.append(f"  Load range: {self.y_load.min():.2f} - {self.y_load.max():.2f}")
        report.append("")
        
        # Model results
        report.append("MODEL PERFORMANCE:")
        for target in ['generation', 'load']:
            report.append(f"\n{target.upper()} PREDICTION:")
            for model_name in self.results.keys():
                if target in model_name:
                    cv_results = self.results[model_name]['cv_results']
                    report.append(f"  {model_name}: MAE = {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
        
        # Best models
        best_models = self.find_best_model()
        report.append("\nBEST MODELS:")
        for target, best in best_models.items():
            report.append(f"  {target}: {best['model_name']} (MAE: {best['cv_score']:.4f})")
        
        # Save report
        report_text = "\n".join(report)
        with open(f"{self.config.OUTPUT_DIR}/training_report.txt", 'w') as f:
            f.write(report_text)
        
        print(report_text)
        return report_text
