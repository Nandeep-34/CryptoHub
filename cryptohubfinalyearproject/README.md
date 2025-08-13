# 🚀 AI Stock Predictor App

A comprehensive stock prediction application using machine learning models including LSTM Neural Networks, Random Forest, Linear Regression, and Support Vector Machines.

## ✨ Features

- **Multiple ML Models**: Choose from LSTM, Random Forest, Linear Regression, and SVM
- **Real-time Data**: Fetches live stock data using Yahoo Finance API
- **Interactive Charts**: Beautiful visualizations with Chart.js
- **Technical Indicators**: RSI, MACD, Bollinger Bands, Moving Averages
- **Prediction Confidence**: AI-calculated confidence scores
- **Responsive Design**: Works on desktop and mobile devices

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Setup Instructions

1. **Clone or download the project files**

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   python app.py
   ```

4. **Open your web browser and navigate to:**
   ```
   http://localhost:5000
   ```

## 🎯 How to Use

1. **Access the Stock Predictor**: Click on "Stock Predictor" in the navigation menu
2. **Enter Stock Symbol**: Type a valid stock symbol (e.g., AAPL, GOOGL, TSLA)
3. **Select Prediction Period**: Choose from 1 day to 3 months
4. **Choose ML Model**: Select your preferred machine learning model
5. **Click "Predict"**: Get AI-powered price predictions with confidence scores

## 🧠 Machine Learning Models

### LSTM Neural Network
- Best for: Long-term trends and complex patterns
- Uses: 60-day historical data with multiple technical indicators
- Layers: 3 LSTM layers with dropout for regularization

### Random Forest
- Best for: Robust predictions with feature importance
- Uses: Ensemble of 100 decision trees
- Features: Technical indicators and price patterns

### Linear Regression
- Best for: Simple trend analysis
- Uses: Multiple linear regression with regularization
- Fast and interpretable results

### Support Vector Machine (SVM)
- Best for: Non-linear pattern recognition
- Uses: RBF kernel for complex relationships
- Good for volatile market conditions

## 📊 Technical Indicators Used

- **Moving Averages**: 5, 10, 20, 50-day MA
- **RSI**: Relative Strength Index (14-period)
- **MACD**: Moving Average Convergence Divergence
- **Bollinger Bands**: Price volatility bands
- **Volume Analysis**: Volume ratios and trends
- **Price Patterns**: High-Low ratios and returns

## 🔧 API Endpoints

- `GET /`: Serve the main application
- `POST /predict`: Get stock price predictions
- `GET /health`: Check API health status

### Prediction API Request:
```json
{
  "symbol": "AAPL",
  "days": 30,
  "model": "lstm"
}
```

### Prediction API Response:
```json
{
  "symbol": "AAPL",
  "currentPrice": 150.25,
  "predictedPrice": 155.80,
  "change": 3.69,
  "changeAmount": 5.55,
  "confidence": 85.2,
  "historicalData": [...],
  "predictedData": [...],
  "labels": [...]
}
```

## ⚠️ Important Notes

- **Educational Purpose**: This app is for educational and research purposes only
- **Not Financial Advice**: Do not use predictions for actual trading decisions
- **Market Risk**: Stock markets are inherently unpredictable
- **Data Dependency**: Predictions quality depends on available historical data

## 🚀 Advanced Usage

### Custom Model Training
The app automatically trains models when you first request predictions for a stock. Models are cached for better performance.

### Adding New Features
You can extend the feature set by modifying the `prepare_features()` method in `app.py`.

### Model Persistence
Models are stored in memory during the session. For production use, consider adding model persistence with joblib or pickle.

## 🐛 Troubleshooting

### Common Issues:

1. **Import Errors**: Make sure all requirements are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **TensorFlow Issues**: If LSTM model fails, it will fallback to other models

3. **Data Fetch Errors**: Check internet connection and stock symbol validity

4. **Port Already in Use**: Change the port in app.py if 5000 is occupied

## 📈 Performance Tips

- **First Prediction**: May take longer as models are trained
- **Subsequent Predictions**: Faster due to model caching
- **Data Quality**: More historical data = better predictions
- **Model Selection**: LSTM for trends, Random Forest for stability

## 🤝 Contributing

Feel free to enhance the application by:
- Adding more technical indicators
- Implementing additional ML models
- Improving the user interface
- Adding more comprehensive error handling

## 📄 License

This project is for educational purposes. Please ensure compliance with data provider terms of service.

---

**Happy Predicting! 📊🚀**