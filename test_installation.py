"""
Test script to verify installation and basic functionality
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    try:
        import pandas as pd
        print("✓ pandas imported successfully")
    except ImportError as e:
        print(f"✗ pandas import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ numpy imported successfully")
    except ImportError as e:
        print(f"✗ numpy import failed: {e}")
        return False
    
    try:
        import tensorflow as tf
        print("✓ tensorflow imported successfully")
        print(f"  TensorFlow version: {tf.__version__}")
    except ImportError as e:
        print(f"✗ tensorflow import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        return False
    
    try:
        import xgboost as xgb
        print("✓ xgboost imported successfully")
    except ImportError as e:
        print(f"✗ xgboost import failed: {e}")
        return False
    
    try:
        import lightgbm as lgb
        print("✓ lightgbm imported successfully")
    except ImportError as e:
        print(f"✗ lightgbm import failed: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ matplotlib imported successfully")
    except ImportError as e:
        print(f"✗ matplotlib import failed: {e}")
        return False
    
    return True

def test_project_imports():
    """Test if project modules can be imported"""
    print("\nTesting project module imports...")
    
    try:
        from config import Config
        print("✓ config imported successfully")
    except ImportError as e:
        print(f"✗ config import failed: {e}")
        return False
    
    try:
        from data_loader import SolarEnergyDataLoader
        print("✓ data_loader imported successfully")
    except ImportError as e:
        print(f"✗ data_loader import failed: {e}")
        return False
    
    try:
        from models import EnsembleModel, LSTMModel
        print("✓ models imported successfully")
    except ImportError as e:
        print(f"✗ models import failed: {e}")
        return False
    
    try:
        from trainer import SolarEnergyTrainer
        print("✓ trainer imported successfully")
    except ImportError as e:
        print(f"✗ trainer import failed: {e}")
        return False
    
    try:
        from predictor import SolarEnergyPredictor
        print("✓ predictor imported successfully")
    except ImportError as e:
        print(f"✗ predictor import failed: {e}")
        return False
    
    return True

def test_data_files():
    """Test if data files exist"""
    print("\nTesting data files...")
    
    from config import Config
    
    required_files = [
        Config.TRAIN_DATA_PATH,
        Config.TEST_DATA_PATH,
        Config.SYSTEMS_DATA_PATH
    ]
    
    all_exist = True
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"✓ {os.path.basename(file_path)} exists")
        else:
            print(f"✗ {os.path.basename(file_path)} missing")
            all_exist = False
    
    return all_exist

def test_data_loading():
    """Test data loading functionality"""
    print("\nTesting data loading...")
    
    try:
        from config import Config
        from data_loader import SolarEnergyDataLoader
        
        # Initialize data loader
        data_loader = SolarEnergyDataLoader(Config)
        
        # Load data
        data_loader.load_data()
        
        print(f"✓ Systems data loaded: {len(data_loader.systems_data)} systems")
        print(f"✓ Training data loaded: {len(data_loader.train_data)} records")
        print(f"✓ Test data loaded: {len(data_loader.test_data)} records")
        
        return True
        
    except Exception as e:
        print(f"✗ Data loading failed: {e}")
        return False

def test_feature_engineering():
    """Test feature engineering functionality"""
    print("\nTesting feature engineering...")
    
    try:
        from config import Config
        from data_loader import SolarEnergyDataLoader
        
        # Initialize data loader
        data_loader = SolarEnergyDataLoader(Config)
        
        # Load data
        data_loader.load_data()
        
        # Prepare features (with limited data for testing)
        sample_data = data_loader.train_data.head(1000)  # Use first 1000 records
        features = data_loader.prepare_features(sample_data, is_training=True)
        
        print(f"✓ Feature engineering completed: {features.shape}")
        print(f"✓ Number of features: {len(data_loader.get_feature_columns())}")
        
        return True
        
    except Exception as e:
        print(f"✗ Feature engineering failed: {e}")
        return False

def test_model_initialization():
    """Test model initialization"""
    print("\nTesting model initialization...")
    
    try:
        from config import Config
        from models import EnsembleModel, LSTMModel
        
        # Test ensemble model
        ensemble_model = EnsembleModel(Config)
        print("✓ Ensemble model initialized")
        
        # Test LSTM model
        lstm_model = LSTMModel(Config)
        print("✓ LSTM model initialized")
        
        return True
        
    except Exception as e:
        print(f"✗ Model initialization failed: {e}")
        return False

def test_tensorflow_gpu():
    """Test TensorFlow GPU availability"""
    print("\nTesting TensorFlow GPU...")
    
    try:
        import tensorflow as tf
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ GPU available: {len(gpus)} device(s)")
            for gpu in gpus:
                print(f"  - {gpu.name}")
        else:
            print("⚠ GPU not available, will use CPU")
        
        # Test basic TensorFlow operation
        a = tf.constant([[1, 2], [3, 4]])
        b = tf.constant([[5, 6], [7, 8]])
        c = tf.matmul(a, b)
        print("✓ TensorFlow basic operations working")
        
        return True
        
    except Exception as e:
        print(f"✗ TensorFlow test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("SOLAR ENERGY PREDICTION - INSTALLATION TEST")
    print("=" * 60)
    
    tests = [
        ("Package Imports", test_imports),
        ("Project Imports", test_project_imports),
        ("Data Files", test_data_files),
        ("Data Loading", test_data_loading),
        ("Feature Engineering", test_feature_engineering),
        ("Model Initialization", test_model_initialization),
        ("TensorFlow GPU", test_tensorflow_gpu)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Installation is successful.")
        print("You can now run the main script with: python main.py --mode full --quick")
    else:
        print(f"\n⚠ {total - passed} test(s) failed. Please check the errors above.")
        print("Make sure all dependencies are installed and data files are present.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
