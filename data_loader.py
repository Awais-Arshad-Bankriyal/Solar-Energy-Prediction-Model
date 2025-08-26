"""
Data loader and preprocessing for Solar Energy Prediction Challenge
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

from config import Config

class SolarEnergyDataLoader:
    def __init__(self, config=Config):
        self.config = config
        self.systems_data = None
        self.train_data = None
        self.test_data = None
        self.feature_scaler = None
        self.target_scaler = None
        
    def load_data(self):
        """Load all datasets"""
        print("Loading datasets...")
        
        # Load systems data
        self.systems_data = pd.read_csv(self.config.SYSTEMS_DATA_PATH)
        print(f"Systems data loaded: {len(self.systems_data)} systems")
        
        # Load training data
        self.train_data = pd.read_csv(self.config.TRAIN_DATA_PATH)
        self.train_data['timestamp'] = pd.to_datetime(self.train_data['timestamp'])
        print(f"Training data loaded: {len(self.train_data)} records")
        
        # Load test data
        self.test_data = pd.read_csv(self.config.TEST_DATA_PATH)
        self.test_data['timestamp'] = pd.to_datetime(self.test_data['timestamp'])
        print(f"Test data loaded: {len(self.test_data)} records")
        
        return self
    
    def merge_system_features(self, df):
        """Merge system features with the main dataset"""
        df = df.merge(self.systems_data, on='system_id', how='left')
        return df
    
    def create_time_features(self, df):
        """Create time-based features"""
        df = df.copy()
        
        # Basic time features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['year'] = df['timestamp'].dt.year
        
        # Derived time features
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_night'] = ((df['hour'] >= 22) | (df['hour'] <= 6)).astype(int)
        df['is_peak_hour'] = ((df['hour'] >= 18) & (df['hour'] <= 22)).astype(int)
        
        # Solar position features (simplified)
        df['solar_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['solar_day'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
        df['solar_month'] = np.sin(2 * np.pi * df['month'] / 12)
        
        return df
    
    def create_lag_features(self, df, target_cols=['generation_W', 'load_W']):
        """Create lag features for time series"""
        df = df.copy()
        
        # Sort by system_id and timestamp
        df = df.sort_values(['system_id', 'timestamp'])
        
        for col in target_cols:
            # Create lag features for different time periods
            for lag in [1, 2, 3, 6, 12, 24]:  # 10min, 20min, 30min, 1h, 2h, 4h
                df[f'{col}_lag_{lag}'] = df.groupby('system_id')[col].shift(lag)
        
        return df
    
    def create_rolling_features(self, df, target_cols=['generation_W', 'load_W']):
        """Create rolling window features"""
        df = df.copy()
        
        # Sort by system_id and timestamp
        df = df.sort_values(['system_id', 'timestamp'])
        
        for col in target_cols:
            # Rolling means for different windows
            for window in [6, 36, 144]:  # 1h, 6h, 24h (in 10-minute intervals)
                df[f'{col}_rolling_mean_{window//6}h'] = df.groupby('system_id')[col].rolling(
                    window=window, min_periods=1
                ).mean().reset_index(0, drop=True)
            
            # Rolling standard deviations
            for window in [6, 36]:  # 1h, 6h
                df[f'{col}_rolling_std_{window//6}h'] = df.groupby('system_id')[col].rolling(
                    window=window, min_periods=1
                ).std().reset_index(0, drop=True)
            
            # Rolling min/max
            for window in [6, 36]:  # 1h, 6h
                df[f'{col}_rolling_min_{window//6}h'] = df.groupby('system_id')[col].rolling(
                    window=window, min_periods=1
                ).min().reset_index(0, drop=True)
                df[f'{col}_rolling_max_{window//6}h'] = df.groupby('system_id')[col].rolling(
                    window=window, min_periods=1
                ).max().reset_index(0, drop=True)
        
        return df
    
    def create_difference_features(self, df, target_cols=['generation_W', 'load_W']):
        """Create difference features"""
        df = df.copy()
        
        # Sort by system_id and timestamp
        df = df.sort_values(['system_id', 'timestamp'])
        
        for col in target_cols:
            # First differences
            df[f'{col}_diff_1'] = df.groupby('system_id')[col].diff(1)
            df[f'{col}_diff_6'] = df.groupby('system_id')[col].diff(6)  # 1 hour difference
            
            # Percentage changes
            df[f'{col}_pct_change_1'] = df.groupby('system_id')[col].pct_change(1)
            df[f'{col}_pct_change_6'] = df.groupby('system_id')[col].pct_change(6)
        
        return df
    
    def create_system_features(self, df):
        """Create system-specific features"""
        df = df.copy()
        
        # Capacity utilization
        df['generation_capacity_ratio'] = df['generation_W'] / df['panels_capacity']
        df['load_capacity_ratio'] = df['load_W'] / df['load_capacity']
        
        # System type encoding
        df['is_commercial'] = (df['connection_type'] == 'COMMERCIAL').astype(int)
        
        # Location encoding (simplified)
        location_counts = df['location'].value_counts()
        df['location_frequency'] = df['location'].map(location_counts)
        
        return df
    
    def create_interaction_features(self, df):
        """Create interaction features"""
        df = df.copy()
        
        # Generation-Load interactions
        df['generation_load_ratio'] = df['generation_W'] / (df['load_W'] + 1e-8)
        df['net_consumption'] = df['load_W'] - df['generation_W']
        
        # Time-based interactions
        df['hour_generation_interaction'] = df['hour'] * df['generation_W']
        df['hour_load_interaction'] = df['hour'] * df['load_W']
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        df = df.copy()
        
        # Forward fill for lag features
        lag_columns = [col for col in df.columns if 'lag' in col]
        df[lag_columns] = df.groupby('system_id')[lag_columns].fillna(method='ffill')
        
        # Backward fill for remaining lag features
        df[lag_columns] = df.groupby('system_id')[lag_columns].fillna(method='bfill')
        
        # Fill remaining missing values with 0
        df = df.fillna(0)
        
        # Handle infinity and extreme values
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            # Replace infinity with NaN
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            
            # Fill NaN with median of the column
            if df[col].isna().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
            
            # Clip extreme values (beyond 3 standard deviations)
            mean_val = df[col].mean()
            std_val = df[col].std()
            lower_bound = mean_val - 3 * std_val
            upper_bound = mean_val + 3 * std_val
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        return df
    
    def prepare_features(self, df, is_training=True):
        """Prepare all features for the model"""
        print("Preparing features...")
        
        # Merge system features
        df = self.merge_system_features(df)
        
        # Create time features
        df = self.create_time_features(df)
        
        # Create lag features
        df = self.create_lag_features(df)
        
        # Create rolling features
        df = self.create_rolling_features(df)
        
        # Create difference features
        df = self.create_difference_features(df)
        
        # Create system features
        df = self.create_system_features(df)
        
        # Create interaction features
        df = self.create_interaction_features(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        print(f"Feature preparation completed. Shape: {df.shape}")
        return df
    
    def get_feature_columns(self):
        """Get list of feature columns for modeling"""
        # Start with basic features
        feature_cols = [
            'hour', 'day_of_week', 'day_of_month', 'month', 'year',
            'is_weekend', 'is_night', 'is_peak_hour',
            'solar_hour', 'solar_day', 'solar_month',
            'panels_capacity', 'load_capacity', 'is_commercial',
            'location_frequency', 'generation_capacity_ratio', 'load_capacity_ratio',
            'generation_load_ratio', 'net_consumption',
            'hour_generation_interaction', 'hour_load_interaction'
        ]
        
        # Add lag features
        for target in ['generation_W', 'load_W']:
            for lag in [1, 2, 3, 6, 12, 24]:
                feature_cols.append(f'{target}_lag_{lag}')
        
        # Add rolling features
        for target in ['generation_W', 'load_W']:
            for window in [1, 6, 24]:
                feature_cols.extend([
                    f'{target}_rolling_mean_{window}h',
                    f'{target}_rolling_std_{window}h' if window in [1, 6] else None,
                    f'{target}_rolling_min_{window}h' if window in [1, 6] else None,
                    f'{target}_rolling_max_{window}h' if window in [1, 6] else None
                ])
        
        # Add difference features
        for target in ['generation_W', 'load_W']:
            feature_cols.extend([
                f'{target}_diff_1', f'{target}_diff_6',
                f'{target}_pct_change_1', f'{target}_pct_change_6'
            ])
        
        # Remove None values
        feature_cols = [col for col in feature_cols if col is not None]
        
        return feature_cols
    
    def prepare_training_data(self):
        """Prepare training data with all features"""
        if self.train_data is None:
            self.load_data()
        
        print("Preparing training data...")
        train_features = self.prepare_features(self.train_data, is_training=True)
        
        # Get feature columns
        feature_cols = self.get_feature_columns()
        
        # Filter to available columns
        available_features = [col for col in feature_cols if col in train_features.columns]
        
        # Prepare X and y
        X = train_features[available_features]
        y_generation = train_features['generation_W']
        y_load = train_features['load_W']
        
        print(f"Training data prepared. X shape: {X.shape}, y shapes: {y_generation.shape}, {y_load.shape}")
        
        return X, y_generation, y_load, available_features
    
    def prepare_test_data(self):
        """Prepare test data with all features"""
        if self.test_data is None:
            self.load_data()
        
        print("Preparing test data...")
        test_features = self.prepare_features(self.test_data, is_training=False)
        
        # Get feature columns
        feature_cols = self.get_feature_columns()
        
        # Filter to available columns
        available_features = [col for col in feature_cols if col in test_features.columns]
        
        # Prepare X
        X_test = test_features[available_features]
        
        print(f"Test data prepared. X shape: {X_test.shape}")
        
        return X_test, test_features, available_features
