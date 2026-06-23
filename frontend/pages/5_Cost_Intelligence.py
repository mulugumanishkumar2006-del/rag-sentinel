import streamlit as st
import pandas as pd
from utils.api_client import api_client
from charts.visualization import plot_token_consumption, plot_model_costs

st.set_page_config(page_title="Cost Intelligence", page_icon="💸", layout="wide")

st.markdown("## 💸 Cost Intelligence & Token Analytics")
st.markdown("Track dollar consumption rates, verify token volume spikes, inspect model distributions, and review next-week forecasts.")
st.divider()

days_range = st.selectbox("Select time window", [7, 30, 90], index=1)

try:
    # Fetch cost metrics from API
    cost_data = api_client.get_cost_metrics(days=days_range)
    
    # 1. High-level Cost Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Accumulated Cost", f"${cost_data['total_cost']:.6f}")
    with col2:
        st.metric("Avg Cost per Request", f"${cost_data['avg_cost_per_request']:.6f}")
    with col3:
        st.metric("Total Tokens Transferred", f"{cost_data['total_tokens']:,}")
    with col4:
        st.metric("Token Split (Input / Output)", f"{cost_data['input_tokens']:,} / {cost_data['output_tokens']:,}")
        
    st.divider()
    
    # 2. Charts row
    col_left, col_right = st.columns(2)
    with col_left:
        # Stacked bar chart showing daily token volumes
        fig_tokens = plot_token_consumption(cost_data.get("spend_trend", []))
        if fig_tokens:
            st.plotly_chart(fig_tokens, use_container_width=True)
        else:
            st.info("Insufficient timeline token history to render charts.")
            
    with col_right:
        # Donut chart showing model distribution
        fig_pie = plot_model_costs(cost_data.get("model_breakdown", []))
        if fig_pie:
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.info("No model distribution records found.")
            
    # 3. Model pricing tables & forecast review
    st.divider()
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        st.markdown("### 🏷️ Active Model Standard Rates")
        st.markdown("""
        Standard pricing for models per 1M tokens:
        
        | Model Name | Input Pricing | Output Pricing |
        | :--- | :---: | :---: |
        | **gpt-4o** | $5.00 | $15.00 |
        | **gpt-4o-mini** | $0.15 | $0.60 |
        | **gpt-3.5-turbo** | $0.50 | $1.50 |
        | **text-embedding-3-small** | $0.02 | $0.00 |
        """)
        
    with col_t2:
        st.markdown("### 🔮 Spend Forecasting (Next 7 days)")
        forecast = cost_data.get("forecast", [])
        if not forecast:
            st.warning("Needs at least 3 active historical days to execute cost forecasting models.")
        else:
            df_fore = pd.DataFrame(forecast)
            st.dataframe(
                df_fore,
                column_config={
                    "date": "Forecasted Date",
                    "cost": "Expected Daily Spend (USD)"
                },
                use_container_width=True
            )

except Exception as e:
    st.error(f"Failed to fetch Cost Intelligence details: {e}")
