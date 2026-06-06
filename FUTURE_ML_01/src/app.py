import streamlit as st
import pandas as pd
import os

# ===== Path =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data", "sales.csv")

# ===== Load Data =====
df = pd.read_csv(data_path)

df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df = df.groupby('Order Date')['Sales'].sum().reset_index()
df.columns = ['Date', 'Sales']
df = df.sort_values('Date')

# ===== UI =====
st.title("📊 Sales Data Dashboard (Simple)")

if st.checkbox("Show Data"):
    st.write(df)

st.subheader("📈 Sales Trend")

st.line_chart(df.set_index('Date'))