"""
Main execution script for Solar Energy Prediction Challenge
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

from config import Config
from data_loader import SolarEnergyDataLoader
from trainer import SolarEnergyTrainer
from predictor import SolarEnergyPredictor

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description='Solar Energy Prediction Challenge')
    parser.add_argument('--mode', choices=['train', 'predict', 'full'], default='full',
                       help='Execution mode: train (training only), predict (prediction only), full (both)')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick mode with reduced training time')
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to saved models for prediction')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SOLAR ENERGY PREDICTION CHALLENGE")
    print("=" * 60)
    print(f"Mode: {args.mode}")
    print(f"Quick mode: {args.quick}")
    print("=" * 60)
    
    # Initialize configuration
    config = Config()
    
    # Adjust configuration for quick mode
    if args.quick:
        print("Running in quick mode with reduced parameters...")
        config.EPOCHS = 10
        config.N_ESTIMATORS = 50
        config.CV_FOLDS = 3
    
    try:
        if args.mode in ['train', 'full']:
            print("\n" + "="*50)
            print("TRAINING PHASE")
            print("="*50)
            
            # Initialize trainer
            trainer = SolarEnergyTrainer(config)
            
            # Train all models
            results = trainer.train_all_models()
            
            # Find best models
            best_models = trainer.find_best_model()
            
            # Generate plots and reports
            trainer.plot_results()
            trainer.generate_report()
            
            # Save models
            trainer.save_models()
            
            print("\nTraining completed successfully!")
        
        if args.mode in ['predict', 'full']:
            print("\n" + "="*50)
            print("PREDICTION PHASE")
            print("="*50)
            
            # Initialize predictor
            predictor = SolarEnergyPredictor(config)
            
            # Determine model path
            model_path = args.model_path if args.model_path else config.MODELS_DIR
            
            # Run prediction pipeline
            submission_path = predictor.run_complete_prediction_pipeline(model_path)
            
            print(f"\nPrediction completed successfully!")
            print(f"Submission file: {submission_path}")
        
        print("\n" + "="*60)
        print("SOLAR ENERGY PREDICTION CHALLENGE COMPLETED!")
        print("="*60)
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def run_exploratory_analysis():
    """Run exploratory data analysis"""
    print("\n" + "="*50)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*50)
    
    config = Config()
    data_loader = SolarEnergyDataLoader(config)
    
    # Load data
    data_loader.load_data()
    
    print("\nData Summary:")
    print(f"Systems data: {len(data_loader.systems_data)} systems")
    print(f"Training data: {len(data_loader.train_data)} records")
    print(f"Test data: {len(data_loader.test_data)} records")
    
    # System information
    print(f"\nSystem types:")
    print(data_loader.systems_data['connection_type'].value_counts())
    
    print(f"\nLocations:")
    print(data_loader.systems_data['location'].value_counts().head(10))
    
    # Time range
    print(f"\nTraining data time range:")
    print(f"  Start: {data_loader.train_data['timestamp'].min()}")
    print(f"  End: {data_loader.train_data['timestamp'].max()}")
    
    print(f"\nTest data time range:")
    print(f"  Start: {data_loader.test_data['timestamp'].min()}")
    print(f"  End: {data_loader.test_data['timestamp'].max()}")
    
    # Value ranges
    print(f"\nTraining data value ranges:")
    print(f"  Generation: {data_loader.train_data['generation_W'].min():.2f} - {data_loader.train_data['generation_W'].max():.2f}")
    print(f"  Load: {data_loader.train_data['load_W'].min():.2f} - {data_loader.train_data['load_W'].max():.2f}")

def run_feature_engineering_demo():
    """Run feature engineering demonstration"""
    print("\n" + "="*50)
    print("FEATURE ENGINEERING DEMONSTRATION")
    print("="*50)
    
    config = Config()
    data_loader = SolarEnergyDataLoader(config)
    
    # Load and prepare data
    data_loader.load_data()
    
    # Prepare features
    X, y_generation, y_load, feature_cols = data_loader.prepare_training_data()
    
    print(f"\nFeature engineering completed:")
    print(f"  Original features: {len(feature_cols)}")
    print(f"  Training samples: {len(X)}")
    print(f"  Feature columns: {feature_cols[:10]}...")  # Show first 10 features
    
    # Show feature statistics
    print(f"\nFeature statistics:")
    print(X.describe())

def run_model_comparison():
    """Run model comparison"""
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    config = Config()
    trainer = SolarEnergyTrainer(config)
    
    # Load and prepare data
    trainer.load_and_prepare_data()
    
    # Compare different models
    from models import EnsembleModel, LSTMModel
    
    models_to_compare = [
        ('Ensemble', EnsembleModel),
        ('LSTM', LSTMModel)
    ]
    
    results = {}
    
    for model_name, model_class in models_to_compare:
        print(f"\nEvaluating {model_name}...")
        
        # Cross-validate
        cv_results = trainer.cross_validate_model(model_class, 'generation', cv_folds=3)
        results[model_name] = cv_results
        
        print(f"  {model_name} MAE: {cv_results['cv_mean']:.4f} ± {cv_results['cv_std']:.4f}")
    
    # Find best model
    best_model = min(results.keys(), key=lambda x: results[x]['cv_mean'])
    print(f"\nBest model: {best_model} (MAE: {results[best_model]['cv_mean']:.4f})")

if __name__ == "__main__":
    # Check if data directory exists
    if not os.path.exists(Config.DATA_DIR):
        print(f"ERROR: Data directory '{Config.DATA_DIR}' not found!")
        print("Please ensure the data files are in the correct location.")
        sys.exit(1)
    
    # Check if required data files exist
    required_files = [
        Config.TRAIN_DATA_PATH,
        Config.TEST_DATA_PATH,
        Config.SYSTEMS_DATA_PATH
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    if missing_files:
        print(f"ERROR: Missing required data files:")
        for f in missing_files:
            print(f"  - {f}")
        sys.exit(1)
    
    # Run main execution
    main()
