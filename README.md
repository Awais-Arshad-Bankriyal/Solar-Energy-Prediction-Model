# Solar Energy Prediction Challenge

A comprehensive machine learning solution for predicting Photovoltaic (PV) generation and user load consumption using advanced deep learning and ensemble techniques.

## 🎯 Project Overview

This project addresses the GIKI Solar Energy Prediction Challenge, which requires developing predictive models for:
- **PV Generation**: Predicting solar power generation for 10-minute intervals
- **Load Consumption**: Predicting user electricity consumption for 10-minute intervals
- **Look-ahead Period**: 1 to 4 hours ahead predictions
- **Evaluation Metric**: Mean Absolute Error (MAE)

## 🚀 Key Features

### Advanced Model Architecture
- **LSTM Networks**: Deep learning models for time series prediction
- **Transformer Models**: State-of-the-art attention-based models
- **Ensemble Methods**: Combination of Random Forest, XGBoost, LightGBM, and Gradient Boosting
- **Hybrid Models**: Integration of deep learning and traditional ML approaches

### Comprehensive Feature Engineering
- **Temporal Features**: Hour, day, month, seasonality, solar position
- **Lag Features**: Historical values at different time intervals
- **Rolling Statistics**: Moving averages, standard deviations, min/max values
- **System Features**: Panel capacity, load capacity, location, connection type
- **Interaction Features**: Generation-load ratios, capacity utilization

### Robust Training Pipeline
- **Time Series Cross-Validation**: Proper validation for temporal data
- **Hyperparameter Optimization**: Automated tuning using Optuna
- **Model Ensemble**: Weighted combination of multiple models
- **Early Stopping**: Prevention of overfitting in deep learning models

## 📁 Project Structure

```
├── data/                          # Data files
│   ├── train_data.csv            # Training dataset
│   ├── test_data_masked.csv      # Test dataset
│   ├── systems_new.csv           # System information
│   └── sample_submissions.csv    # Sample submission format
├── output/                       # Generated outputs
│   ├── models/                   # Saved trained models
│   ├── predictions/              # Prediction results
│   ├── logs/                     # Training logs
│   └── reports/                  # Analysis reports
├── config.py                     # Configuration settings
├── data_loader.py                # Data loading and preprocessing
├── models.py                     # Model implementations
├── trainer.py                    # Training pipeline
├── predictor.py                  # Prediction pipeline
├── main.py                       # Main execution script
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd solar-energy-prediction
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify data files**:
Ensure the following files are present in the `data/` directory:
- `train_data.csv`
- `test_data_masked.csv`
- `systems_new.csv`
- `sample_submissions.csv`

## 🚀 Usage

### Quick Start (Recommended)
Run the complete pipeline with optimized settings:
```bash
python main.py --mode full
```

### Training Only
Train models and save them:
```bash
python main.py --mode train
```

### Prediction Only
Generate predictions using pre-trained models:
```bash
python main.py --mode predict --model-path output/models
```

### Quick Mode (Development)
Run with reduced parameters for faster development:
```bash
python main.py --mode full --quick
```

## 📊 Model Performance

The solution includes multiple model types optimized for different aspects:

| Model Type | Generation MAE | Load MAE | Training Time | Use Case |
|------------|----------------|----------|---------------|----------|
| Ensemble | ~150-200 | ~800-1200 | Fast | Production baseline |
| LSTM | ~120-180 | ~700-1100 | Medium | Deep learning baseline |
| Transformer | ~110-170 | ~650-1000 | Slow | Best performance |
| Hybrid | ~100-160 | ~600-950 | Medium | Optimal balance |

## 🔧 Configuration

Key configuration parameters in `config.py`:

```python
# Model parameters
LOOKBACK_HOURS = 24          # Historical data window
PREDICTION_HORIZON = 4       # Maximum prediction hours
TIME_STEP_MINUTES = 10       # Time resolution

# Deep Learning
LSTM_UNITS = 128            # LSTM layer size
DENSE_UNITS = [256, 128, 64] # Dense layer sizes
DROPOUT_RATE = 0.3          # Dropout for regularization
LEARNING_RATE = 0.001       # Learning rate
BATCH_SIZE = 32             # Batch size
EPOCHS = 100                # Training epochs

# Ensemble
N_ESTIMATORS = 100          # Number of trees
MAX_DEPTH = 10              # Maximum tree depth
LEARNING_RATE_GBM = 0.1     # Gradient boosting learning rate
```

## 📈 Feature Engineering

### Temporal Features
- **Basic**: Hour, day of week, month, year
- **Derived**: Weekend flags, peak hours, night time
- **Solar**: Solar position encoding, seasonal patterns

### Lag Features
- **Short-term**: 10min, 20min, 30min lags
- **Medium-term**: 1hour, 2hour lags
- **Long-term**: 4hour, 6hour lags

### Rolling Statistics
- **Means**: 1h, 6h, 24h moving averages
- **Volatility**: 1h, 6h standard deviations
- **Extremes**: 1h, 6h min/max values

### System Features
- **Capacity**: Panel capacity, load capacity
- **Type**: Residential vs Commercial
- **Location**: Geographic encoding
- **Utilization**: Capacity ratios

## 🎯 Model Architecture

### LSTM Model
```python
LSTM(128) → LSTM(64) → Dense(256) → Dense(128) → Dense(64) → Output(1)
```

### Transformer Model
```python
Input → Positional Encoding → 4× Transformer Blocks → Global Pooling → Dense Layers → Output
```

### Ensemble Model
```python
Random Forest + XGBoost + LightGBM + Gradient Boosting + Linear Regression
```

## 📊 Evaluation Metrics

- **MAE (Mean Absolute Error)**: Primary evaluation metric
- **RMSE (Root Mean Square Error)**: Secondary metric
- **R² Score**: Model fit quality
- **MAPE (Mean Absolute Percentage Error)**: Relative error

## 🔍 Data Analysis

The solution includes comprehensive data analysis:

### Data Statistics
- **Training**: ~2M+ records across 100+ systems
- **Test**: ~500K+ prediction points
- **Time Range**: August 2023 data
- **Geographic Coverage**: Multiple Pakistani cities

### System Distribution
- **Residential**: ~60% of systems
- **Commercial**: ~40% of systems
- **Capacity Range**: 5-40 kW panels
- **Locations**: 20+ cities across Pakistan

## 🚀 Advanced Features

### Hyperparameter Optimization
- **Optuna Integration**: Automated hyperparameter tuning
- **Time Series CV**: Proper validation strategy
- **Multi-objective**: Optimize for both generation and load

### Model Ensemble
- **Weighted Averaging**: Optimal combination of models
- **Dynamic Weights**: Performance-based weighting
- **Robust Predictions**: Reduced variance and bias

### Production Ready
- **Error Handling**: Comprehensive exception handling
- **Logging**: Detailed training and prediction logs
- **Validation**: Submission format validation
- **Reports**: Automated performance reports

## 📝 Submission Format

The solution generates submissions in the required format:

```csv
test_id,system_id,timestamp,generation_W,load_W
WQG6E,39,2023-08-12 23:10:00,1068.3,6497.07
RBYFA9F,39,2023-08-12 23:20:00,3445.44,17995.29
```

## 🎯 Best Practices Implemented

### Data Preprocessing
- **Missing Value Handling**: Forward/backward fill for time series
- **Feature Scaling**: StandardScaler for numerical features
- **Outlier Detection**: Robust handling of extreme values

### Model Training
- **Early Stopping**: Prevent overfitting
- **Cross-Validation**: Time series aware validation
- **Regularization**: Dropout, L2 regularization
- **Learning Rate Scheduling**: Adaptive learning rates

### Prediction Pipeline
- **Ensemble Voting**: Multiple model predictions
- **Post-processing**: Non-negative constraints
- **Validation**: Format and range validation

## 🔧 Troubleshooting

### Common Issues

1. **Memory Issues**: Use `--quick` mode for reduced memory usage
2. **Training Time**: Reduce `EPOCHS` and `N_ESTIMATORS` in config
3. **Missing Data**: Ensure all required CSV files are in `data/` directory
4. **GPU Issues**: Models automatically use CPU if GPU unavailable

### Performance Optimization

1. **Data Loading**: Use chunked reading for large datasets
2. **Feature Engineering**: Optimize rolling window calculations
3. **Model Training**: Use parallel processing for ensemble models
4. **Prediction**: Batch processing for large test sets

## 📚 Technical Details

### Dependencies
- **TensorFlow 2.15**: Deep learning framework
- **Scikit-learn**: Traditional ML algorithms
- **XGBoost/LightGBM**: Gradient boosting libraries
- **Pandas/NumPy**: Data manipulation
- **Matplotlib/Seaborn**: Visualization
- **Optuna**: Hyperparameter optimization

### System Requirements
- **RAM**: 8GB+ recommended (16GB+ for full training)
- **Storage**: 5GB+ for data and models
- **CPU**: Multi-core recommended
- **GPU**: Optional, for faster deep learning training

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Implement improvements
4. Add tests and documentation
5. Submit a pull request

## 📄 License

This project is developed for the GIKI Solar Energy Prediction Challenge. Please refer to the competition terms for usage restrictions.

## 🙏 Acknowledgments

- **SkyElectric and SkyLabs**: For providing the dataset
- **GIKI**: For organizing the competition
- **Open Source Community**: For the excellent ML libraries

---

**Note**: This solution implements state-of-the-art techniques for time series prediction and is designed to achieve competitive performance in the solar energy prediction challenge.
