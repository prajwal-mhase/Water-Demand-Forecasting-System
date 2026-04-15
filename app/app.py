import streamlit as st
import numpy as np
import pandas as pd
import pickle
from tensorflow.keras.models import load_model
import os

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Water Intelligence Pro", layout="wide")

# ---------------- STYLE ----------------
st.markdown("""
<style>
.main {background-color: #0E1117;}
h1, h2, h3 {color: #00BFFF;}
.stMetric {background-color:#1c1f26;padding:15px;border-radius:10px;}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("💧 Water Intelligence Pro Dashboard")
st.markdown("Advanced analytics • Forecasting • Global comparison")

# ---------------- LOAD DATA ----------------
data_path = os.path.join("..", "data", "cleaned_global_water_consumption.csv")
df = pd.read_csv(data_path)

df.rename(columns={
    'Year': 'date',
    'Total Water Consumption (Billion Cubic Meters)': 'consumption'
}, inplace=True)

df['date'] = pd.to_datetime(df['date'], format='%Y')

# ---------------- SIDEBAR ----------------
st.sidebar.header("⚙️ Controls")

countries = df['Country'].unique()

selected_country = st.sidebar.selectbox("🌍 Select Country", countries)
compare_countries = st.sidebar.multiselect(
    "📊 Compare Countries",
    countries,
    default=list(countries[:3])
)

forecast_years = st.sidebar.slider("🔮 Forecast Years", 1, 10, 5)

# Filter selected country
df_country = df[df['Country'] == selected_country].copy()
df_country.sort_values('date', inplace=True)

# ---------------- LOAD MODEL ----------------
model_path = os.path.join("..", "model", "water_model.h5")
scaler_path = os.path.join("..", "model", "scaler.pkl")

model = load_model(model_path, compile=False)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# ---------------- KPI ----------------
latest = df_country['consumption'].iloc[-1]
avg = df_country['consumption'].mean()
growth = df_country['consumption'].pct_change().mean() * 100

col1, col2, col3 = st.columns(3)
col1.metric("💧 Latest", f"{latest:.2f}")
col2.metric("📊 Average", f"{avg:.2f}")
col3.metric("📈 Growth %", f"{growth:.2f}%")

# ---------------- TABS ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Trends", "🌍 Global Insights", "🔮 Forecast", "🧠 Analysis"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("📈 Consumption Trend")

    df_country['rolling'] = df_country['consumption'].rolling(3).mean()

    st.line_chart(df_country.set_index('date')[['consumption', 'rolling']])

    st.subheader("📉 Distribution")
    st.bar_chart(df_country.set_index('date')['consumption'])

# ================= TAB 2 =================
with tab2:
    st.subheader("🌍 Multi-Country Comparison")

    df_multi = df[df['Country'].isin(compare_countries)]

    pivot_df = df_multi.pivot(index='date', columns='Country', values='consumption')

    st.line_chart(pivot_df)

    st.subheader("🥧 Share of Global Consumption")

    latest_year = df['date'].max()
    df_latest = df[df['date'] == latest_year]

    top5 = df_latest.groupby('Country')['consumption'].sum().nlargest(5)

    st.bar_chart(top5)

# ================= TAB 3 =================
with tab3:
    st.subheader("🔮 Future Forecast")

    last_values = df_country['consumption'].values[-5:]
    future_preds = []
    current_input = last_values.copy()

    for _ in range(forecast_years):
        scaled = scaler.transform(current_input.reshape(-1, 1))
        X_input = scaled.reshape(1, 5, 1)

        pred = model.predict(X_input, verbose=0)
        pred_value = scaler.inverse_transform(pred)[0][0]

        future_preds.append(pred_value)
        current_input = np.append(current_input[1:], pred_value)

    last_year = df_country['date'].dt.year.iloc[-1]
    future_years_list = [last_year + i + 1 for i in range(forecast_years)]

    forecast_df = pd.DataFrame({
        "Year": future_years_list,
        "Prediction": future_preds
    })

    st.line_chart(forecast_df.set_index("Year"))

# ================= TAB 4 =================
with tab4:
    st.subheader("🧠 Data Insights")

    corr = df_country.select_dtypes(include=np.number).corr()

    st.write("📊 Correlation Matrix")
    st.dataframe(corr)

    st.subheader("🌧️ Rainfall vs Consumption")

    if 'Rainfall Impact (Annual Precipitation in mm)' in df.columns:
        temp_df = df_country.copy()
        temp_df['rainfall'] = df[df['Country'] == selected_country][
            'Rainfall Impact (Annual Precipitation in mm)'
        ].values

        st.scatter_chart(temp_df[['rainfall', 'consumption']])
