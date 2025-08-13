from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import joblib
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class StockPredictor:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.models = {}
        
    def fetch_stock_data(self, symbol, period='2y'):
        """Fetch historical stock data"""
        try:
            stock = yf.Ticker(symbol)
            data = stock.history(period=period)
            return data
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
            return None
    
    def prepare_features(self, data):
        """Prepare technical indicators and features"""
        df = data.copy()
        
        # Basic price features
        df['Returns'] = df['Close'].pct_change()
        df['High_Low'] = (df['High'] - df['Low']) / df['Close']
        df['Price_Change'] = (df['Close'] - df['Open']) / df['Open']
        
        # Moving averages
        df['MA_5'] = df['Close'].rolling(window=5).mean()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_20'] = df['Close'].rolling(window=20).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        
        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df['BB_Middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
        df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
        
        # Volume indicators
        df['Volume_MA'] = df['Volume'].rolling(window=10).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        # MACD
        exp1 = df['Close'].ewm(span=12).mean()
        exp2 = df['Close'].ewm(span=26).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Histogram'] = df['MACD'] - df['MACD_Signal']
        
        return df.dropna()
    
    def create_lstm_model(self, X_train, y_train, time_steps=60):
        """Create and train LSTM model"""
        model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(time_steps, X_train.shape[2])),
            Dropout(0.2),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        # Train the model
        model.fit(X_train, y_train, batch_size=32, epochs=50, verbose=0)
        
        return model
    
    def prepare_lstm_data(self, data, time_steps=60):
        """Prepare data for LSTM model"""
        features = ['Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'RSI', 'MACD', 'BB_Width']
        df = data[features].values
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(df)
        
        X, y = [], []
        for i in range(time_steps, len(scaled_data)):
            X.append(scaled_data[i-time_steps:i])
            y.append(scaled_data[i, 0])  # Close price
        
        return np.array(X), np.array(y)
    
    def train_models(self, symbol, data):
        """Train multiple ML models"""
        # Prepare features
        df = self.prepare_features(data)
        
        # Feature columns for traditional ML models
        feature_cols = ['Returns', 'High_Low', 'Price_Change', 'MA_5', 'MA_10', 'MA_20', 'MA_50', 
                       'RSI', 'BB_Width', 'Volume_Ratio', 'MACD', 'MACD_Signal', 'MACD_Histogram']
        
        # Prepare data for traditional ML models
        X = df[feature_cols].fillna(0).values
        y = df['Close'].shift(-1).fillna(df['Close']).values  # Next day's close price
        
        # Split data (80% train, 20% test)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Scale features
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        models = {}
        
        # Linear Regression
        lr_model = LinearRegression()
        lr_model.fit(X_train_scaled, y_train)
        models['linear'] = lr_model
        
        # Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        models['random_forest'] = rf_model
        
        # Support Vector Machine
        svm_model = SVR(kernel='rbf', C=1.0, epsilon=0.1)
        svm_model.fit(X_train_scaled, y_train)
        models['svm'] = svm_model
        
        # LSTM Model
        try:
            X_lstm, y_lstm = self.prepare_lstm_data(df)
            if len(X_lstm) > 100:  # Ensure we have enough data
                split_lstm = int(len(X_lstm) * 0.8)
                X_lstm_train = X_lstm[:split_lstm]
                y_lstm_train = y_lstm[:split_lstm]
                lstm_model = self.create_lstm_model(X_lstm_train, y_lstm_train)
                models['lstm'] = lstm_model
        except Exception as e:
            print(f"LSTM training failed: {e}")
        
        self.models[symbol] = {
            'models': models,
            'scaler': scaler,
            'feature_cols': feature_cols,
            'last_data': df.tail(60)  # Keep last 60 days for prediction
        }
        
        return models
    
    def predict_price(self, symbol, model_type='lstm', days=30):
        """Make price predictions"""
        try:
            # Fetch fresh data
            data = self.fetch_stock_data(symbol)
            if data is None or len(data) < 100:
                return None
            
            # Train models if not already trained
            if symbol not in self.models:
                self.train_models(symbol, data)
            
            model_data = self.models[symbol]
            models = model_data['models']
            scaler = model_data['scaler']
            feature_cols = model_data['feature_cols']
            
            if model_type not in models:
                model_type = 'linear'  # Fallback
            
            # Prepare recent data for prediction
            df = self.prepare_features(data)
            current_price = df['Close'].iloc[-1]
            
            # Make prediction based on model type
            if model_type == 'lstm' and 'lstm' in models:
                # LSTM prediction
                recent_data = df.tail(60)
                features = ['Close', 'Volume', 'MA_5', 'MA_10', 'MA_20', 'RSI', 'MACD', 'BB_Width']
                lstm_input = self.scaler.transform(recent_data[features].fillna(0).values)
                lstm_input = lstm_input.reshape(1, lstm_input.shape[0], lstm_input.shape[1])
                prediction_scaled = models['lstm'].predict(lstm_input)
                
                # Create dummy array for inverse transform
                dummy = np.zeros((1, len(features)))
                dummy[0, 0] = prediction_scaled[0, 0]
                prediction = self.scaler.inverse_transform(dummy)[0, 0]
            else:
                # Traditional ML models
                recent_features = df[feature_cols].fillna(0).iloc[-1].values.reshape(1, -1)
                recent_features_scaled = scaler.transform(recent_features)
                prediction = models[model_type].predict(recent_features_scaled)[0]
            
            # Calculate confidence based on recent volatility
            recent_returns = df['Returns'].tail(30)
            volatility = recent_returns.std()
            confidence = max(70, min(95, 85 - (volatility * 1000)))
            
            # Generate historical data for chart
            historical_data = df['Close'].tail(30).tolist()
            
            # Simple trend-based future prediction for chart
            trend = (prediction - current_price) / days
            predicted_data = []
            for i in range(1, days + 1):
                future_price = current_price + (trend * i)
                # Add some realistic noise
                noise = np.random.normal(0, current_price * 0.01)
                predicted_data.append(max(0, future_price + noise))
            
            # Generate labels
            labels = []
            for i in range(30, 0, -1):
                date = datetime.now() - timedelta(days=i)
                labels.append(date.strftime('%m/%d'))
            
            for i in range(1, days + 1):
                date = datetime.now() + timedelta(days=i)
                labels.append(date.strftime('%m/%d'))
            
            return {
                'symbol': symbol,
                'currentPrice': round(current_price, 2),
                'predictedPrice': round(prediction, 2),
                'change': round(((prediction - current_price) / current_price) * 100, 2),
                'changeAmount': round(prediction - current_price, 2),
                'confidence': round(confidence, 1),
                'historicalData': [round(x, 2) for x in historical_data],
                'predictedData': [round(x, 2) for x in predicted_data],
                'labels': labels
            }
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None

# Initialize predictor
predictor = StockPredictor()

# ----------------------
# Auth/Users: SQLite setup
# ----------------------

DB_PATH = 'users.db'

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    try:
        conn = get_db_connection()
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_login TEXT
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

init_db()

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory('.', filename)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        symbol = data.get('symbol', 'AAPL')
        days = int(data.get('days', 30))
        model_type = data.get('model', 'lstm')
        
        # Make prediction
        result = predictor.predict_price(symbol, model_type, days)
        
        if result is None:
            return jsonify({'error': 'Failed to generate prediction'}), 400
        
        return jsonify(result)
        
    except Exception as e:
        print(f"API error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

# ----------------------
# Auth API: Register & Login
# ----------------------

@app.route('/api/register', methods=['POST'])
def register():
    try:
        data = request.get_json(force=True) or {}
        name = (data.get('name') or '').strip()
        email = (data.get('email') or '').strip().lower()
        password = (data.get('password') or '').strip()

        if not name or not email or not password:
            return jsonify({'success': False, 'message': 'Name, email and password are required'}), 400

        if len(password) < 6:
            return jsonify({'success': False, 'message': 'Password must be at least 6 characters'}), 400

        password_hash = generate_password_hash(password)

        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)',
                (name, email, password_hash, datetime.now().isoformat())
            )
            conn.commit()
            cur = conn.execute('SELECT id, name, email, created_at FROM users WHERE email = ?', (email,))
            row = cur.fetchone()
        except sqlite3.IntegrityError:
            return jsonify({'success': False, 'message': 'Email already registered'}), 409
        finally:
            conn.close()

        return jsonify({'success': True, 'message': 'Registration successful', 'user': dict(row)}), 201
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/login', methods=['POST'])
def login():
    try:
        data = request.get_json(force=True) or {}
        email = (data.get('email') or '').strip().lower()
        password = (data.get('password') or '').strip()

        if not email or not password:
            return jsonify({'success': False, 'message': 'Email and password are required'}), 400

        conn = get_db_connection()
        try:
            cur = conn.execute('SELECT * FROM users WHERE email = ?', (email,))
            row = cur.fetchone()
            if not row or not check_password_hash(row['password_hash'], password):
                return jsonify({'success': False, 'message': 'Invalid email or password'}), 401

            conn.execute('UPDATE users SET last_login = ? WHERE id = ?', (datetime.now().isoformat(), row['id']))
            conn.commit()
            user = { 'id': row['id'], 'name': row['name'], 'email': row['email'], 'created_at': row['created_at'] }
        finally:
            conn.close()

        return jsonify({'success': True, 'message': 'Login successful', 'user': user})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

if __name__ == '__main__':
    print("🚀 Starting Stock Prediction API...")
    print("📊 Loading ML models...")
    print("🌐 Server will be available at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)