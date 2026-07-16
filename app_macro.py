import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import warnings
from datetime import datetime, timedelta, date
from streamlit_autorefresh import st_autorefresh
import os

warnings.filterwarnings('ignore')

# --- 페이지 설정 ---
st.set_page_config(page_title="Macro Fusion | Live Trading", page_icon="🌍", layout="wide")
st_autorefresh(interval=60000, limit=None, key="auto_refresh_timer")

st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] { background-color: #0E1117; color: #EAECEF; }
    .main-title { font-size: 45px; font-weight: 900; color: #FFD700; text-align: center; }
    .sub-title { font-size: 18px; color: #A0AEC0; text-align: center; margin-bottom: 20px; }
    </style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🌍 Macro Fusion Pro Tracker</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Real-time BTC & Macro Indicators (Yahoo Finance Engine)</p>', unsafe_allow_html=True)

st.sidebar.title("⚙️ System Status")
st.sidebar.markdown("---")

# 차트 표시용 슬라이더
chart_days = st.sidebar.slider("📊 차트 표시 기간 (일)", min_value=1, max_value=7, value=2)

# 시뮬레이션용 시작일
default_start_date = date(datetime.now().year, 7, 15)
start_date = st.sidebar.date_input("📅 시뮬레이션 시작일", value=default_start_date)

# 신뢰도 임계값 설정
conf_threshold = st.sidebar.slider("🎯 AI 예측 확신도 임계값", min_value=0.33, max_value=0.90, value=0.45, step=0.01)

@st.cache_data(ttl=50)
def get_live_macro_data(start_d):
    days = (datetime.now().date() - start_d).days
    if days <= 0: days = 1
    fetch_period = f"{min(days + 5, 59)}d"

    # 1. 비트코인 데이터 (yfinance)
    btc_ticker = yf.Ticker("BTC-USD")
    btc_df = btc_ticker.history(interval="15m", period=fetch_period)
    if btc_df.empty:
        raise ValueError("야후 파이낸스에서 비트코인 데이터를 가져오지 못했습니다.")
    
    btc_df.index = btc_df.index.tz_convert('Asia/Seoul').tz_localize(None).astype('datetime64[ns]')
    btc_df = btc_df[['Open', 'High', 'Low', 'Close', 'Volume']]
    btc_df.rename(columns={'Close': 'BTC_Close'}, inplace=True)

    # 2. 매크로 지표 데이터
    tickers = {'NASDAQ': 'NQ=F', 'DXY': 'DX-Y.NYB', 'OIL': 'CL=F', 'TREASURY': '^TNX'}
    df_dict = {}
    for name, ticker in tickers.items():
        tmp_df = yf.Ticker(ticker).history(interval='15m', period=fetch_period)
        if not tmp_df.empty:
            tmp_df = tmp_df[['Close']]
            tmp_df.columns = [f'{name}_Close']
            tmp_df.index = tmp_df.index.tz_convert('Asia/Seoul').tz_localize(None).astype('datetime64[ns]')
            df_dict[name] = tmp_df

    merged_df = btc_df.copy().sort_index()
    for name in tickers.keys():
        if name in df_dict:
            tmp = df_dict[name].dropna().sort_index()
            merged_df = pd.merge_asof(merged_df, tmp, left_index=True, right_index=True, direction='backward')

    merged_df.dropna(inplace=True)

    for name in ['BTC', 'NASDAQ', 'DXY', 'OIL', 'TREASURY']:
        if f'{name}_Close' in merged_df.columns:
            merged_df[f'{name}_Ret_15m'] = merged_df[f'{name}_Close'].pct_change(1)
            merged_df[f'{name}_Ret_1H'] = merged_df[f'{name}_Close'].pct_change(4)
            merged_df[f'{name}_Ret_4H'] = merged_df[f'{name}_Close'].pct_change(16)

    merged_df['Base_Model_Pred'] = np.where(merged_df['BTC_Close'].rolling(7).mean() > merged_df['BTC_Close'].rolling(20).mean(), 2, 0)
    merged_df['Prev_Close'] = merged_df['BTC_Close'].shift(1)
    merged_df['TR'] = np.abs(merged_df['High'] - merged_df['Low'])
    merged_df['ATR_Approx'] = merged_df['TR'].rolling(window=14).mean().fillna(merged_df['BTC_Close'] * 0.003)

    merged_df.dropna(inplace=True)
    return merged_df

try:
    df = get_live_macro_data(start_date)
    model_path = './data/model/xgboost_macro_15m.pkl'
    if not os.path.exists(model_path): model_path = 'xgboost_macro_15m.pkl'
    model_macro = joblib.load(model_path)

    feature_cols = ['Base_Model_Pred', 'BTC_Ret_15m', 'BTC_Ret_1H', 'BTC_Ret_4H',
                    'NASDAQ_Ret_15m', 'NASDAQ_Ret_1H', 'NASDAQ_Ret_4H',
                    'DXY_Ret_15m', 'DXY_Ret_1H', 'DXY_Ret_4H',
                    'OIL_Ret_15m', 'OIL_Ret_1H', 'OIL_Ret_4H',
                    'TREASURY_Ret_15m', 'TREASURY_Ret_1H', 'TREASURY_Ret_4H']

    probs = model_macro.predict_proba(df[feature_cols])
    preds = []
    for p in probs:
        if p[2] >= conf_threshold: preds.append(2)
        elif p[0] >= conf_threshold: preds.append(0)
        else: preds.append(1)
    df['Macro_Pred'] = preds

    chart_points = chart_days * 96
    chart_df = df.iloc[-chart_points:]

    fig = go.Figure(data=[go.Candlestick(x=chart_df.index,
                    open=chart_df['Open'], high=chart_df['High'], low=chart_df['Low'], close=chart_df['BTC_Close'],
                    increasing_line_color='#00E676', decreasing_line_color='#FF3D00', name='BTC')])

    pred_up = chart_df[chart_df['Macro_Pred'] == 2]
    pred_down = chart_df[chart_df['Macro_Pred'] == 0]

    fig.add_trace(go.Scatter(x=pred_up.index, y=pred_up['Low'] * 0.995,
                             mode='markers', marker=dict(symbol='triangle-up', size=16, color='cyan', line=dict(width=2, color='white')), name='🟢 Macro Long'))
    fig.add_trace(go.Scatter(x=pred_down.index, y=pred_down['High'] * 1.005,
                             mode='markers', marker=dict(symbol='triangle-down', size=16, color='magenta', line=dict(width=2, color='white')), name='🔴 Macro Short'))

    fig.update_layout(title=f'Live Macro Signals (YFinance Engine) | Threshold: {conf_threshold}', template='plotly_dark', xaxis_rangeslider_visible=False, height=500)
    st.plotly_chart(fig, use_container_width=True)

    # (시뮬레이션 로직 생략 - 이전과 동일)
except Exception as e:
    st.error(f"오류 발생: {e}")
