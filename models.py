"""
Advanced models for Solar Energy Prediction Challenge
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

from config import Config

class BaseModel:
    """Base class for all models"""
    def __init__(self, config=Config):
        self.config = config
        self.model = None
        self.scaler = None
        self.is_fitted = False
        
    def fit(self, X, y):
        """Fit the model"""
        raise NotImplementedError
        
    def predict(self, X):
        """Make predictions"""
        raise NotImplementedError
        
    def save_model(self, filepath):
        """Save the model"""
        raise NotImplementedError
        
    def load_model(self, filepath):
        """Load the model"""
        raise NotImplementedError

class LSTMModel(BaseModel):
    """LSTM model for time series prediction"""
    
    def __init__(self, config=Config, sequence_length=144):  # 24 hours of 10-minute data
        super().__init__(config)
        self.sequence_length = sequence_length
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        
    def create_sequences(self, X, y, sequence_length):
        """Create sequences for LSTM"""
        X_seq, y_seq = [], []
        
        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:(i + sequence_length)])
            y_seq.append(y[i + sequence_length])
            
        return np.array(X_seq), np.array(y_seq)
    
    def build_model(self, input_shape):
        """Build LSTM model architecture"""
        model = keras.Sequential([
            # LSTM layers
            layers.LSTM(self.config.LSTM_UNITS, return_sequences=True, 
                       input_shape=input_shape, dropout=self.config.DROPOUT_RATE),
            layers.LSTM(self.config.LSTM_UNITS // 2, return_sequences=False, 
                       dropout=self.config.DROPOUT_RATE),
            
            # Dense layers
            layers.Dense(self.config.DENSE_UNITS[0], activation='relu'),
            layers.Dropout(self.config.DROPOUT_RATE),
            layers.Dense(self.config.DENSE_UNITS[1], activation='relu'),
            layers.Dropout(self.config.DROPOUT_RATE),
            layers.Dense(self.config.DENSE_UNITS[2], activation='relu'),
            
            # Output layer
            layers.Dense(1)
        ])
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def fit(self, X, y):
        """Fit the LSTM model"""
        print("Training LSTM model...")
        
        # Scale features and targets
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled, self.sequence_length)
        
        # Build model
        self.model = self.build_model((self.sequence_length, X.shape[1]))
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=self.config.EARLY_STOPPING_PATIENCE, 
            restore_best_weights=True
        )
        
        # Train model
        history = self.model.fit(
            X_seq, y_seq,
            batch_size=self.config.BATCH_SIZE,
            epochs=self.config.EPOCHS,
            validation_split=self.config.VALIDATION_SPLIT,
            callbacks=[early_stopping],
            verbose=1
        )
        
        self.is_fitted = True
        return history
    
    def predict(self, X):
        """Make predictions with LSTM model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Create sequences for prediction
        predictions = []
        for i in range(len(X_scaled) - self.sequence_length + 1):
            seq = X_scaled[i:(i + self.sequence_length)]
            pred = self.model.predict(seq.reshape(1, self.sequence_length, X.shape[1]), verbose=0)
            predictions.append(pred[0, 0])
        
        # Pad with zeros for the first sequence_length-1 predictions
        padded_predictions = [0] * (self.sequence_length - 1) + predictions
        
        # Inverse transform
        predictions_scaled = np.array(padded_predictions).reshape(-1, 1)
        predictions = self.target_scaler.inverse_transform(predictions_scaled).flatten()
        
        return predictions
    
    def save_model(self, filepath):
        """Save the LSTM model"""
        if self.is_fitted:
            self.model.save(filepath)
            joblib.dump(self.feature_scaler, filepath + '_feature_scaler.pkl')
            joblib.dump(self.target_scaler, filepath + '_target_scaler.pkl')
    
    def load_model(self, filepath):
        """Load the LSTM model"""
        self.model = keras.models.load_model(filepath)
        self.feature_scaler = joblib.load(filepath + '_feature_scaler.pkl')
        self.target_scaler = joblib.load(filepath + '_target_scaler.pkl')
        self.is_fitted = True

class TransformerModel(BaseModel):
    """Transformer model for time series prediction"""
    
    def __init__(self, config=Config, sequence_length=144):
        super().__init__(config)
        self.sequence_length = sequence_length
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        
    def transformer_encoder(self, inputs, head_size, num_heads, ff_dim, dropout=0):
        """Transformer encoder block"""
        # Multi-head attention
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=head_size, dropout=dropout
        )(inputs, inputs)
        
        # Add & Norm
        attention_output = layers.Dropout(dropout)(attention_output)
        attention_output = layers.LayerNormalization(epsilon=1e-6)(inputs + attention_output)
        
        # Feed-forward network
        ffn_output = layers.Dense(ff_dim, activation="relu")(attention_output)
        ffn_output = layers.Dense(inputs.shape[-1])(ffn_output)
        ffn_output = layers.Dropout(dropout)(ffn_output)
        
        # Add & Norm
        return layers.LayerNormalization(epsilon=1e-6)(attention_output + ffn_output)
    
    def build_model(self, input_shape):
        """Build Transformer model architecture"""
        inputs = layers.Input(shape=input_shape)
        
        # Positional encoding
        pos_encoding = self.positional_encoding(input_shape[0], input_shape[1])
        x = inputs + pos_encoding
        
        # Transformer blocks
        for _ in range(4):  # Number of transformer blocks
            x = self.transformer_encoder(x, 64, 8, 256, self.config.DROPOUT_RATE)
        
        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Dense layers
        for units in self.config.DENSE_UNITS:
            x = layers.Dense(units, activation="relu")(x)
            x = layers.Dropout(self.config.DROPOUT_RATE)(x)
        
        # Output layer
        outputs = layers.Dense(1)(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.config.LEARNING_RATE)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def positional_encoding(self, position, d_model):
        """Positional encoding for transformer"""
        def get_angles(pos, i, d_model):
            angle_rates = 1 / np.power(10000, (2 * (i//2)) / np.float32(d_model))
            return pos * angle_rates
        
        angle_rads = get_angles(np.arange(position)[:, np.newaxis],
                               np.arange(d_model)[np.newaxis, :],
                               d_model)
        
        # Apply sin to even indices
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
        
        # Apply cos to odd indices
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
        
        pos_encoding = angle_rads[np.newaxis, ...]
        
        return tf.cast(pos_encoding, dtype=tf.float32)
    
    def create_sequences(self, X, y, sequence_length):
        """Create sequences for transformer"""
        X_seq, y_seq = [], []
        
        for i in range(len(X) - sequence_length):
            X_seq.append(X[i:(i + sequence_length)])
            y_seq.append(y[i + sequence_length])
            
        return np.array(X_seq), np.array(y_seq)
    
    def fit(self, X, y):
        """Fit the Transformer model"""
        print("Training Transformer model...")
        
        # Scale features and targets
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_scaled, y_scaled, self.sequence_length)
        
        # Build model
        self.model = self.build_model((self.sequence_length, X.shape[1]))
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=self.config.EARLY_STOPPING_PATIENCE, 
            restore_best_weights=True
        )
        
        # Train model
        history = self.model.fit(
            X_seq, y_seq,
            batch_size=self.config.BATCH_SIZE,
            epochs=self.config.EPOCHS,
            validation_split=self.config.VALIDATION_SPLIT,
            callbacks=[early_stopping],
            verbose=1
        )
        
        self.is_fitted = True
        return history
    
    def predict(self, X):
        """Make predictions with Transformer model"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Create sequences for prediction
        predictions = []
        for i in range(len(X_scaled) - self.sequence_length + 1):
            seq = X_scaled[i:(i + self.sequence_length)]
            pred = self.model.predict(seq.reshape(1, self.sequence_length, X.shape[1]), verbose=0)
            predictions.append(pred[0, 0])
        
        # Pad with zeros for the first sequence_length-1 predictions
        padded_predictions = [0] * (self.sequence_length - 1) + predictions
        
        # Inverse transform
        predictions_scaled = np.array(padded_predictions).reshape(-1, 1)
        predictions = self.target_scaler.inverse_transform(predictions_scaled).flatten()
        
        return predictions
    
    def save_model(self, filepath):
        """Save the Transformer model"""
        if self.is_fitted:
            self.model.save(filepath)
            joblib.dump(self.feature_scaler, filepath + '_feature_scaler.pkl')
            joblib.dump(self.target_scaler, filepath + '_target_scaler.pkl')
    
    def load_model(self, filepath):
        """Load the Transformer model"""
        self.model = keras.models.load_model(filepath)
        self.feature_scaler = joblib.load(filepath + '_feature_scaler.pkl')
        self.target_scaler = joblib.load(filepath + '_target_scaler.pkl')
        self.is_fitted = True

class EnsembleModel(BaseModel):
    """Ensemble model combining multiple algorithms"""
    
    def __init__(self, config=Config):
        super().__init__(config)
        self.models = {}
        self.scalers = {}
        self.feature_scaler = StandardScaler()
        
    def fit(self, X, y):
        """Fit ensemble of models"""
        print("Training ensemble models...")
        
        # Scale features
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Initialize models
        self.models = {
            'random_forest': RandomForestRegressor(
                n_estimators=self.config.N_ESTIMATORS,
                max_depth=self.config.MAX_DEPTH,
                random_state=self.config.RANDOM_STATE,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=self.config.N_ESTIMATORS,
                max_depth=self.config.MAX_DEPTH,
                learning_rate=self.config.LEARNING_RATE_GBM,
                random_state=self.config.RANDOM_STATE
            ),
            'xgboost': xgb.XGBRegressor(
                n_estimators=self.config.N_ESTIMATORS,
                max_depth=self.config.MAX_DEPTH,
                learning_rate=self.config.LEARNING_RATE_GBM,
                random_state=self.config.RANDOM_STATE,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMRegressor(
                n_estimators=self.config.N_ESTIMATORS,
                max_depth=self.config.MAX_DEPTH,
                learning_rate=self.config.LEARNING_RATE_GBM,
                random_state=self.config.RANDOM_STATE,
                n_jobs=-1,
                verbose=-1
            ),
            'linear_regression': LinearRegression()
        }
        
        # Train each model
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_scaled, y)
        
        self.is_fitted = True
    
    def predict(self, X):
        """Make ensemble predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Scale features
        X_scaled = self.feature_scaler.transform(X)
        
        # Get predictions from all models
        predictions = {}
        for name, model in self.models.items():
            predictions[name] = model.predict(X_scaled)
        
        # Ensemble predictions (weighted average)
        weights = {
            'random_forest': 0.25,
            'gradient_boosting': 0.25,
            'xgboost': 0.25,
            'lightgbm': 0.20,
            'linear_regression': 0.05
        }
        
        ensemble_pred = np.zeros(len(X))
        for name, pred in predictions.items():
            ensemble_pred += weights[name] * pred
        
        return ensemble_pred
    
    def save_model(self, filepath):
        """Save the ensemble model"""
        if self.is_fitted:
            joblib.dump(self.models, filepath + '_models.pkl')
            joblib.dump(self.feature_scaler, filepath + '_scaler.pkl')
    
    def load_model(self, filepath):
        """Load the ensemble model"""
        self.models = joblib.load(filepath + '_models.pkl')
        self.feature_scaler = joblib.load(filepath + '_scaler.pkl')
        self.is_fitted = True

class HybridModel(BaseModel):
    """Hybrid model combining deep learning and traditional ML"""
    
    def __init__(self, config=Config):
        super().__init__(config)
        self.lstm_model = LSTMModel(config)
        self.ensemble_model = EnsembleModel(config)
        self.feature_scaler = StandardScaler()
        
    def fit(self, X, y):
        """Fit hybrid model"""
        print("Training hybrid model...")
        
        # Scale features
        X_scaled = self.feature_scaler.fit_transform(X)
        
        # Train ensemble model
        self.ensemble_model.fit(X, y)
        
        # Train LSTM model (with limited data to avoid overfitting)
        sample_size = min(10000, len(X))
        indices = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X.iloc[indices]
        y_sample = y.iloc[indices]
        
        self.lstm_model.fit(X_sample, y_sample)
        
        self.is_fitted = True
    
    def predict(self, X):
        """Make hybrid predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Get predictions from both models
        ensemble_pred = self.ensemble_model.predict(X)
        lstm_pred = self.lstm_model.predict(X)
        
        # Combine predictions (weighted average)
        hybrid_pred = 0.7 * ensemble_pred + 0.3 * lstm_pred
        
        return hybrid_pred
    
    def save_model(self, filepath):
        """Save the hybrid model"""
        if self.is_fitted:
            self.ensemble_model.save_model(filepath + '_ensemble')
            self.lstm_model.save_model(filepath + '_lstm')
            joblib.dump(self.feature_scaler, filepath + '_scaler.pkl')
    
    def load_model(self, filepath):
        """Load the hybrid model"""
        self.ensemble_model.load_model(filepath + '_ensemble')
        self.lstm_model.load_model(filepath + '_lstm')
        self.feature_scaler = joblib.load(filepath + '_scaler.pkl')
        self.is_fitted = True
