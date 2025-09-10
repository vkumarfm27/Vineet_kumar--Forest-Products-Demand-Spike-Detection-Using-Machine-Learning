import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

FEATURES = [
    'search_interest_ma_4w','search_interest_ma_12w','search_interest_std_12w',
    'search_interest_lag_1w','search_interest_lag_2w','search_interest_lag_4w',
    'seasonal_factor','covid_impact','trend_factor',
    'gdp_urb_interaction','forest_pop_interaction',
    'month_sin','month_cos','week_sin','week_cos',
    'region_mean_interest','category_mean_interest'
]

@st.cache_data
def load_data():
    df = pd.read_excel('iit_dataset_enhanced.xlsx')
    df['date'] = pd.to_datetime(df['date'])
    return df

@st.cache_resource
def load_model(path):
    return joblib.load(path)

df = load_data()

st.set_page_config(layout="wide", page_title="Forest Products Spike Detector")
st.title("🌳 Forest Products Demand Spike Detector")

state = st.sidebar.selectbox("Select State", sorted(df['state'].unique()))
product = st.sidebar.selectbox("Select Product", sorted(df['product'].unique()))
date_range = st.sidebar.date_input("Select Date Range",
                                 [df['date'].min(), df['date'].max()])

filtered = df[
    (df['state'] == state) &
    (df['product'] == product) &
    (df['date'] >= pd.to_datetime(date_range[0])) &
    (df['date'] <= pd.to_datetime(date_range[1]))
]

st.subheader(f"Search Interest Over Time for {product} in {state}")
fig = px.line(filtered, x='date', y='search_interest', title='Search Interest')
fig.add_scatter(x=filtered[filtered['is_spike']==1]['date'],
                y=filtered[filtered['is_spike']==1]['search_interest'],
                mode='markers', name='Spikes', marker=dict(color='red', size=8))
st.plotly_chart(fig, use_container_width=True)

if not filtered.empty:
    model = load_model('randomforest_spike_model.pkl')
    input_features = filtered.tail(1)[FEATURES]
    prob = model.predict_proba(input_features)[0][1]
    st.metric("Next Week Spike Probability", f"{prob*100:.1f}%")
else:
    st.write("No data available for the selected filters.")

st.subheader("Regional Spike Rate (Latest Week)")

latest_week = df[df['date'] == df['date'].max()]
state_spike_rate = latest_week.groupby('state')['is_spike'].mean().reset_index()
fig2 = px.choropleth(state_spike_rate,
                     locations='state',
                     locationmode='country names',
                     color='is_spike',
                     color_continuous_scale='Reds',
                     title='Spike Rate by State')
fig2.update_geos(fitbounds="locations", visible=False)
st.plotly_chart(fig2, use_container_width=True)
