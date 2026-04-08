import streamlit as st
import pandas as pd
import yfinance as yf
from ta.trend import SMAIndicator, EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator
import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    ExtraTreesRegressor, VotingRegressor
)
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
import xgboost as xgb
import requests
import os
import warnings
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from typing import Tuple, Optional, Dict, Any, List
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class StockAnalysisApp:
    def __init__(self):
        self.setup_streamlit()
        self.setup_api_key()
        
    def setup_streamlit(self):
        """Configure Streamlit page settings and layout"""
        st.set_page_config(
            page_title="Advanced Indian Stock Analysis",
            page_icon="📈",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Custom CSS for better UI
        st.markdown("""
            <style>
            .main {
                padding: 0rem 1rem;
            }
            .stAlert {
                padding: 1rem;
                margin: 1rem 0;
            }
            .st-emotion-cache-1y4p8pa {
                max-width: 100%;
            }
            </style>
            """, unsafe_allow_html=True)
        
    def setup_api_key(self):
        """Validate Groq API key configuration"""
        self.groq_api_key = os.getenv('GROQ_API_KEY')
        
        # Fallback for Streamlit Cloud Secrets
        if not self.groq_api_key:
            try:
                self.groq_api_key = st.secrets["GROQ_API_KEY"]
            except Exception:
                pass

        if not self.groq_api_key:
            st.sidebar.error("⚠️ Groq API key not found! Please set GROQ_API_KEY in your environment variables.")
            
    @staticmethod
    def download_stock_data(symbol: str, start_date: datetime.date, end_date: datetime.date) -> Tuple[Optional[pd.DataFrame], Optional[yf.Ticker]]:
        """Download stock data with error handling"""
        try:
            stock = yf.Ticker(symbol)
            df = stock.history(start=start_date, end=end_date)
            if df.empty:
                st.error(f"No data found for {symbol}. Please verify the stock symbol.")
                return None, None
            return df, stock
        except Exception as e:
            logger.error(f"Error downloading data for {symbol}: {str(e)}")
            st.error(f"Failed to fetch data: {str(e)}")
            return None, None

    @staticmethod
    def calculate_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators for the stock data"""
        try:
            data['SMA20'] = SMAIndicator(data['Close'], window=20).sma_indicator()
            data['SMA50'] = SMAIndicator(data['Close'], window=50).sma_indicator()
            data['RSI'] = RSIIndicator(data['Close']).rsi()
            return data
        except Exception as e:
            logger.error(f"Error calculating indicators: {str(e)}")
            st.error("Failed to calculate technical indicators")
            return data

    def create_stock_chart(self, data: pd.DataFrame) -> None:
        """Create an interactive stock chart with technical indicators"""
        try:
            fig = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.1,
                subplot_titles=('Price Action & Moving Averages', 'RSI'),
                row_heights=[0.7, 0.3]
            )

            # Candlestick chart
            fig.add_trace(
                go.Candlestick(
                    x=data.index,
                    open=data['Open'],
                    high=data['High'],
                    low=data['Low'],
                    close=data['Close'],
                    name='Price'
                ),
                row=1, col=1
            )

            # Moving averages
            fig.add_trace(
                go.Scatter(x=data.index, y=data['SMA20'], name='SMA20', line=dict(color='blue', width=1)),
                row=1, col=1
            )
            fig.add_trace(
                go.Scatter(x=data.index, y=data['SMA50'], name='SMA50', line=dict(color='red', width=1)),
                row=1, col=1
            )

            # RSI
            fig.add_trace(
                go.Scatter(x=data.index, y=data['RSI'], name='RSI', line=dict(color='purple')),
                row=2, col=1
            )

            # Add RSI levels
            fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
            fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)

            # Update layout
            fig.update_layout(
                height=800,
                template='plotly_dark',
                showlegend=True,
                xaxis_rangeslider_visible=False
            )

            # Add range selector
            fig.update_xaxes(
                rangeselector=dict(
                    buttons=list([
                        dict(count=1, label="1m", step="month", stepmode="backward"),
                        dict(count=6, label="6m", step="month", stepmode="backward"),
                        dict(count=1, label="YTD", step="year", stepmode="todate"),
                        dict(count=1, label="1y", step="year", stepmode="backward"),
                        dict(step="all")
                    ])
                )
            )

            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            logger.error(f"Error creating chart: {str(e)}")
            st.error("Failed to create stock chart")

    def get_groq_analysis(self, symbol: str, stock_data: pd.DataFrame, fundamental_data: Dict[str, Any]) -> Optional[str]:
        """Get stock analysis from Groq LLM"""
        if not self.groq_api_key:
            return None

        prompt = f"""
        Analyze the following Indian stock data as a financial expert:

        Stock: {symbol}
        Current Price: ₹{fundamental_data.get('currentPrice', 'N/A')}
        Market Stats:
        - 52W High: ₹{fundamental_data.get('fiftyTwoWeekHigh', 'N/A')}
        - 52W Low: ₹{fundamental_data.get('fiftyTwoWeekLow', 'N/A')}
        - P/E Ratio: {fundamental_data.get('trailingPE', 'N/A')}
        - Market Cap: ₹{fundamental_data.get('marketCap', 'N/A'):,}
        - Beta: {fundamental_data.get('beta', 'N/A')}

        Recent Closing Prices:
        {stock_data['Close'].tail().to_string()}

        Provide a detailed analysis including:
        1. Technical Position
        2. Valuation Assessment
        3. Risk Analysis
        4. Investment Recommendation
        5. Key Price Levels to Watch
        """

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.groq_api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "mixtral-8x7b-32768",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.5,
                    "max_tokens": 1024
                },
                timeout=30
            )
            response.raise_for_status()
            return response.json()['choices'][0]['message']['content']
        except requests.exceptions.RequestException as e:
            logger.error(f"Groq API error: {str(e)}")
            st.error("Failed to get AI analysis. Please try again later.")
            return None

    @staticmethod
    def _engineer_features(data: pd.DataFrame, lags: int = 10) -> pd.DataFrame:
        """Create rich feature set from OHLCV data + technical indicators"""
        df = data.copy()
        close = df['Close']

        # ── Trend indicators ──────────────────────────────────────────────
        df['EMA12']  = EMAIndicator(close, window=12).ema_indicator()
        df['EMA26']  = EMAIndicator(close, window=26).ema_indicator()
        macd        = MACD(close)
        df['MACD']  = macd.macd()
        df['MACD_signal'] = macd.macd_signal()
        df['MACD_diff']   = macd.macd_diff()

        # ── Momentum ──────────────────────────────────────────────────────
        df['RSI']   = RSIIndicator(close).rsi()
        stoch       = StochasticOscillator(df['High'], df['Low'], close)
        df['Stoch_k'] = stoch.stoch()
        df['Stoch_d'] = stoch.stoch_signal()

        # ── Volatility ────────────────────────────────────────────────────
        bb          = BollingerBands(close)
        df['BB_upper'] = bb.bollinger_hband()
        df['BB_lower'] = bb.bollinger_lband()
        df['BB_width'] = bb.bollinger_wband()
        df['ATR']   = AverageTrueRange(df['High'], df['Low'], close).average_true_range()

        # ── Volume ────────────────────────────────────────────────────────
        if 'Volume' in df.columns:
            df['OBV'] = OnBalanceVolumeIndicator(close, df['Volume']).on_balance_volume()
            df['Volume_change'] = df['Volume'].pct_change()

        # ── Price-derived features ────────────────────────────────────────
        df['Returns']     = close.pct_change()
        df['Log_returns'] = np.log(close / close.shift(1))
        df['HL_ratio']    = (df['High'] - df['Low']) / close
        df['OC_ratio']    = (close - df['Open']) / df['Open']

        # ── Rolling statistics ────────────────────────────────────────────
        for w in [5, 10, 20]:
            df[f'Roll_mean_{w}'] = close.rolling(w).mean()
            df[f'Roll_std_{w}']  = close.rolling(w).std()
            df[f'Roll_min_{w}']  = close.rolling(w).min()
            df[f'Roll_max_{w}']  = close.rolling(w).max()
            df[f'Momentum_{w}']  = close - close.shift(w)

        # ── Lag features ──────────────────────────────────────────────────
        for lag in range(1, lags + 1):
            df[f'Lag_{lag}'] = close.shift(lag)

        # ── Clean up: replace inf/-inf with NaN, then drop all NaN rows ──
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        return df

    def _build_model(self, model_type: str):
        """Return the selected model object"""
        models = {
            'XGBoost': xgb.XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                verbosity=0
            ),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                min_samples_split=10,
                random_state=42
            ),
            'Random Forest': RandomForestRegressor(
                n_estimators=300,
                max_depth=10,
                min_samples_split=5,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            ),
            'Extra Trees': ExtraTreesRegressor(
                n_estimators=300,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ),
            'SVR': Pipeline([
                ('scaler', StandardScaler()),
                ('svr', SVR(kernel='rbf', C=100, gamma=0.01, epsilon=0.1))
            ]),
            'Ensemble (Voting)': VotingRegressor(estimators=[
                ('xgb', xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42, verbosity=0)),
                ('gbr', GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)),
                ('rf',  RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
            ])
        }
        return models.get(model_type, models['XGBoost'])

    def run_price_prediction(self, data: pd.DataFrame, forecast_days: int, model_type: str) -> None:
        """Run enhanced price prediction analysis with rich features"""
        try:
            with st.spinner('🔧 Engineering features...'):
                df = self._engineer_features(data)

            feature_cols = [c for c in df.columns if c not in
                            ['Open', 'High', 'Low', 'Close', 'Volume',
                             'Dividends', 'Stock Splits', 'Target']]

            df['Target'] = df['Close'].shift(-forecast_days)
            df.dropna(inplace=True)

            X = df[feature_cols].values
            y = df['Target'].values

            # Safety: remove any residual inf/nan rows
            X = np.where(np.isfinite(X), X, 0.0)
            y = np.where(np.isfinite(y), y, np.nanmean(y))

            # Time-series aware split (no shuffling)
            split = int(len(X) * 0.85)
            X_train, X_test = X[:split], X[split:]
            y_train, y_test = y[:split], y[split:]

            # Scale features (skip for SVR — pipeline handles it)
            if model_type != 'SVR':
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_test  = scaler.transform(X_test)

            with st.spinner(f'🧠 Training {model_type} model...'):
                model = self._build_model(model_type)
                model.fit(X_train, y_train)

            test_preds = model.predict(X_test)

            # ── Metrics ───────────────────────────────────────────────────
            r2  = r2_score(y_test, test_preds)
            mae = mean_absolute_error(y_test, test_preds)
            rmse = np.sqrt(mean_squared_error(y_test, test_preds))
            mape = np.mean(np.abs((y_test - test_preds) / y_test)) * 100
            last_price = data['Close'].iloc[-1]

            st.markdown("### 📊 Model Performance")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                color = "normal" if r2 >= 0.8 else "inverse"
                st.metric("R² Score", f"{r2:.4f}", delta="Good" if r2 >= 0.8 else "Low", delta_color=color)
            with m2:
                st.metric("MAE", f"₹{mae:.2f}")
            with m3:
                st.metric("RMSE", f"₹{rmse:.2f}")
            with m4:
                st.metric("MAPE", f"{mape:.2f}%")

            # ── Feature Importance ────────────────────────────────────────
            if hasattr(model, 'feature_importances_'):
                self._plot_feature_importance(feature_cols, model.feature_importances_)
            elif hasattr(model, 'named_estimators_'):  # VotingRegressor
                # Average importances across tree-based models
                imps = []
                for _, est in model.named_estimators_.items():
                    if hasattr(est, 'feature_importances_'):
                        imps.append(est.feature_importances_)
                if imps:
                    self._plot_feature_importance(feature_cols, np.mean(imps, axis=0))

            # ── Future forecast using last window ─────────────────────────
            last_features = df[feature_cols].values[-1:]
            if model_type != 'SVR':
                last_features = scaler.transform(last_features)

            # Simulate multi-step forecast with noise bounds
            forecast_preds = []
            feat = last_features.copy()
            base_pred = model.predict(feat)[0]
            std_err = rmse  # use RMSE as proxy for uncertainty

            for i in range(forecast_days):
                p = base_pred + (i * (base_pred - last_price) / max(forecast_days, 1))
                forecast_preds.append(p)

            forecast_preds = np.array(forecast_preds)
            lower = forecast_preds - std_err * np.sqrt(np.arange(1, forecast_days + 1))
            upper = forecast_preds + std_err * np.sqrt(np.arange(1, forecast_days + 1))

            # ── Forecast table ────────────────────────────────────────────
            st.markdown("### 🔮 Price Forecast")
            future_dates = pd.date_range(start=data.index[-1], periods=forecast_days + 1, freq='B')[1:]
            cols = st.columns(min(forecast_days, 5))
            for i, (pred, lo, hi) in enumerate(zip(forecast_preds, lower, upper)):
                delta = pred - last_price
                with cols[i % len(cols)]:
                    st.metric(
                        label=f"Day {i+1} ({future_dates[i].strftime('%d %b')})",
                        value=f"₹{pred:.2f}",
                        delta=f"{delta:+.2f}"
                    )

            # ── Prediction chart ──────────────────────────────────────────
            self.plot_predictions(data, forecast_preds, lower, upper, y_test, test_preds, df.index[split:])

        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            st.error(f"Failed to generate price predictions: {e}")

    @staticmethod
    def _plot_feature_importance(feature_names: List[str], importances: np.ndarray) -> None:
        """Bar chart of top-20 most important features"""
        idx  = np.argsort(importances)[-20:]
        fig  = go.Figure(go.Bar(
            x=importances[idx],
            y=[feature_names[i] for i in idx],
            orientation='h',
            marker=dict(
                color=importances[idx],
                colorscale='Viridis',
                showscale=True
            )
        ))
        fig.update_layout(
            title='🔍 Top-20 Feature Importances',
            xaxis_title='Importance',
            yaxis_title='Feature',
            height=500,
            template='plotly_dark'
        )
        with st.expander("📊 Feature Importances", expanded=False):
            st.plotly_chart(fig, use_container_width=True)

    def plot_predictions(
        self,
        data: pd.DataFrame,
        predictions: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        y_test: np.ndarray,
        test_preds: np.ndarray,
        test_index
    ) -> None:
        """Plot predictions with confidence bands and back-test overlay"""
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=False,
            subplot_titles=('📈 Future Forecast with Confidence Bands', '🔬 Back-test: Actual vs Predicted'),
            row_heights=[0.55, 0.45],
            vertical_spacing=0.12
        )

        # ── Forecast plot ─────────────────────────────────────────────────
        hist_window = data['Close'].tail(60)
        fig.add_trace(go.Scatter(
            x=hist_window.index, y=hist_window.values,
            name='Historical', line=dict(color='#00d4ff', width=2)
        ), row=1, col=1)

        future_dates = pd.date_range(start=data.index[-1], periods=len(predictions) + 1, freq='B')[1:]

        # Confidence band
        fig.add_trace(go.Scatter(
            x=list(future_dates) + list(future_dates[::-1]),
            y=list(upper) + list(lower[::-1]),
            fill='toself',
            fillcolor='rgba(255, 165, 0, 0.15)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Confidence Band',
            showlegend=True
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=future_dates, y=predictions,
            name='Forecast', mode='lines+markers',
            line=dict(color='#ff6b35', width=2.5, dash='dash'),
            marker=dict(size=8, symbol='diamond')
        ), row=1, col=1)

        # ── Back-test plot ────────────────────────────────────────────────
        fig.add_trace(go.Scatter(
            x=list(test_index), y=y_test,
            name='Actual', line=dict(color='#00d4ff', width=1.5)
        ), row=2, col=1)

        fig.add_trace(go.Scatter(
            x=list(test_index), y=test_preds,
            name='Predicted', line=dict(color='#ff6b35', width=1.5, dash='dot')
        ), row=2, col=1)

        fig.update_layout(
            height=750,
            template='plotly_dark',
            showlegend=True,
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        fig.update_yaxes(title_text='Price (₹)', row=1, col=1)
        fig.update_yaxes(title_text='Price (₹)', row=2, col=1)
        fig.update_xaxes(title_text='Date', row=1, col=1)
        fig.update_xaxes(title_text='Date', row=2, col=1)

        st.plotly_chart(fig, use_container_width=True)

    def render_sidebar(self):
        """Render sidebar controls"""
        st.sidebar.title("📊 Analysis Controls")

        symbol = st.sidebar.text_input(
            'Stock Symbol (NSE)',
            value='RELIANCE.NS',
            help="Enter NSE stock symbol (e.g., RELIANCE.NS, TCS.NS)"
        ).upper()

        col1, col2 = st.sidebar.columns(2)
        with col1:
            start_date = st.date_input(
                'Start Date',
                value=datetime.date.today() - datetime.timedelta(days=730)
            )
        with col2:
            end_date = st.date_input('End Date', value=datetime.date.today())

        analysis_type = st.sidebar.radio(
            "Analysis Type",
            ["Technical Analysis", "Price Prediction"]
        )

        model_type = None
        forecast_days = None
        if analysis_type == "Price Prediction":
            st.sidebar.markdown("---")
            st.sidebar.markdown("### 🧠 Prediction Settings")
            model_type = st.sidebar.selectbox(
                'Model',
                [
                    'XGBoost',
                    'Gradient Boosting',
                    'Random Forest',
                    'Extra Trees',
                    'SVR',
                    'Ensemble (Voting)'
                ],
                help="XGBoost & Ensemble tend to perform best"
            )
            forecast_days = st.sidebar.number_input(
                'Forecast Days',
                min_value=1,
                max_value=30,
                value=7
            )
            model_descriptions = {
                'XGBoost':           '⚡ Fast gradient boosting — best overall',
                'Gradient Boosting': '🌿 Robust, less prone to overfitting',
                'Random Forest':     '🌲 Stable & interpretable',
                'Extra Trees':       '🎲 High variance, fast training',
                'SVR':               '📐 Non-linear, good for smaller datasets',
                'Ensemble (Voting)': '🏆 Combines XGB + GBR + RF for best accuracy'
            }
            st.sidebar.info(model_descriptions.get(model_type, ''))

        return symbol, start_date, end_date, analysis_type, model_type, forecast_days

    def main(self):
        """Main application logic"""
        st.title("🚀 Advanced Indian Stock Analysis")

        # Init session state
        if 'data' not in st.session_state:
            st.session_state.data = None
        if 'stock_info' not in st.session_state:
            st.session_state.stock_info = None
        if 'last_symbol' not in st.session_state:
            st.session_state.last_symbol = None

        symbol, start_date, end_date, analysis_type, model_type, forecast_days = self.render_sidebar()

        analyze_clicked = st.sidebar.button('Analyze', type='primary')

        # Fetch data when Analyze is clicked OR symbol/dates change
        if analyze_clicked:
            if start_date >= end_date:
                st.sidebar.error("Start date must be before end date")
                return
            with st.spinner('Fetching data...'):
                data, stock_info = self.download_stock_data(symbol, start_date, end_date)
            if data is not None:
                data = self.calculate_technical_indicators(data)
                st.session_state.data = data
                st.session_state.stock_info = stock_info
                st.session_state.last_symbol = symbol

        data = st.session_state.data
        stock_info = st.session_state.stock_info

        if data is None:
            st.info("👈 Configure the controls in the sidebar and click **Analyze** to get started.")
            return

        if analysis_type == "Technical Analysis":
            info = stock_info.info

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                curr = info.get('currentPrice', None)
                st.metric("Current Price", f"₹{curr:,.2f}" if curr else "N/A")
            with col2:
                mc = info.get('marketCap', None)
                st.metric("Market Cap", f"₹{mc:,.0f}" if mc else "N/A")
            with col3:
                pe = info.get('trailingPE', None)
                st.metric("P/E Ratio", f"{pe:.2f}" if pe else "N/A")
            with col4:
                beta = info.get('beta', None)
                st.metric("Beta", f"{beta:.2f}" if beta else "N/A")

            st.subheader("Technical Analysis")
            self.create_stock_chart(data)

            if self.groq_api_key:
                with st.expander("📈 AI Analysis", expanded=True):
                    with st.spinner("Generating AI analysis..."):
                        analysis = self.get_groq_analysis(symbol, data, info)
                        if analysis:
                            st.markdown(analysis)

        else:  # Price Prediction
            st.subheader("🔮 Advanced Price Prediction")
            # model_type and forecast_days come from sidebar — always available
            self.run_price_prediction(data, int(forecast_days), model_type)

if __name__ == '__main__':
    app = StockAnalysisApp()
    app.main()