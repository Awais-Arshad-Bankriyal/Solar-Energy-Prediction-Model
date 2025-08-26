"""
Configuration file for Solar Energy Prediction Challenge
"""

import os
from datetime import datetime

class Config:
    # Data paths
    DATA_DIR = "data"
    TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_data.csv")
    TEST_DATA_PATH = os.path.join(DATA_DIR, "test_data_masked.csv")
    SYSTEMS_DATA_PATH = os.path.join(DATA_DIR, "systems_new.csv")
    SAMPLE_SUBMISSIONS_PATH = os.path.join(DATA_DIR, "sample_submissions.csv")
    
    # Output paths
    OUTPUT_DIR = "output"
    MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
    PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, "predictions")
    LOGS_DIR = os.path.join(OUTPUT_DIR, "logs")
    
    # Create directories if they don't exist
    for dir_path in [OUTPUT_DIR, MODELS_DIR, PREDICTIONS_DIR, LOGS_DIR]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Model parameters
    LOOKBACK_HOURS = 24  # Historical data to use for prediction
    PREDICTION_HORIZON = 4  # Maximum prediction horizon in hours
    TIME_STEP_MINUTES = 10  # Time step in minutes
    
    # Feature engineering
    FEATURE_COLUMNS = [
        'hour', 'day_of_week', 'day_of_month', 'month', 'year',
        'is_weekend', 'is_night', 'is_peak_hour',
        'generation_lag_1', 'generation_lag_2', 'generation_lag_3', 'generation_lag_6',
        'load_lag_1', 'load_lag_2', 'load_lag_3', 'load_lag_6',
        'generation_rolling_mean_1h', 'generation_rolling_mean_6h', 'generation_rolling_mean_24h',
        'load_rolling_mean_1h', 'load_rolling_mean_6h', 'load_rolling_mean_24h',
        'generation_rolling_std_1h', 'generation_rolling_std_6h',
        'load_rolling_std_1h', 'load_rolling_std_6h',
        'generation_diff_1', 'generation_diff_6',
        'load_diff_1', 'load_diff_6',
        'panels_capacity', 'load_capacity', 'is_commercial'
    ]
    
    # Deep Learning parameters
    LSTM_UNITS = 128
    DENSE_UNITS = [256, 128, 64]
    DROPOUT_RATE = 0.3
    LEARNING_RATE = 0.001
    BATCH_SIZE = 32
    EPOCHS = 100
    EARLY_STOPPING_PATIENCE = 15
    VALIDATION_SPLIT = 0.2
    
    # Training parameters
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    
    # Ensemble parameters
    N_ESTIMATORS = 100
    MAX_DEPTH = 10
    LEARNING_RATE_GBM = 0.1
    
    # Cross-validation
    CV_FOLDS = 5
    
    # Submission
    SUBMISSION_FILENAME = f"submission_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Weather features (if available)
    WEATHER_FEATURES = [
        'temperature', 'humidity', 'wind_speed', 'cloud_cover', 'solar_radiation'
    ]
