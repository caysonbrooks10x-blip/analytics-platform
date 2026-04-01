"""Data Analytics Platform - Streamlit Dashboard"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    border-radius: 10px;
    color: white;
    text-align: center;
}
.stMetric {
    background: #f0f2f6;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# Import data generators
from data_generator import generate_sales_data, generate_customer_data, generate_funnel_data

@st.cache_data
def load_data():
    """Load and cache all data."""
    sales = generate_sales_data(days=365)
    customers = generate_customer_data(n_customers=500)
    funnel = generate_funnel_data()
    return sales, customers, funnel

def main():
    # Load data
    sales_df, customers_df, funnel_df = load_data()
    
    # Sidebar navigation
    st.sidebar.title("📊 Analytics Platform")
    st.sidebar.markdown("---")
    
    pages = {
        "🏠 Dashboard Overview": "dashboard",
        "📈 Sales Forecasting": "forecasting",
        "👥 Customer Analytics": "customer",
        "🔄 Funnel Analyzer": "funnel"
    }
    
    selected_page = st.sidebar.radio("Navigate", list(pages.keys()))
    st.sidebar.markdown("---")
    st.sidebar.info("Real-time analytics on sample e-commerce data.")
    
    if pages[selected_page] == "dashboard":
        show_dashboard(sales_df, customers_df, funnel_df)
    elif pages[selected_page] == "forecasting":
        show_forecasting(sales_df)
    elif pages[selected_page] == "customer":
        show_customer_analytics(customers_df, sales_df)
    elif pages[selected_page] == "funnel":
        show_funnel_analyzer(funnel_df, sales_df)

def show_dashboard(sales_df, customers_df, funnel_df):
    """Main dashboard with key metrics."""
    st.title("📊 Dashboard Overview")
    
    # Key Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    
    total_revenue = sales_df['amount'].sum()
    total_customers = customers_df['customer_id'].nunique()
    avg_order_value = sales_df.groupby('date')['amount'].sum().mean()
    conversion_rate = funnel_df[funnel_df['stage'] == 'Purchase Complete']['conversion_rate'].values[0]
    
    with col1:
        st.metric("Total Revenue", f"${total_revenue:,.0f}", f"{total_revenue/total_customers:.0f}/customer")
    with col2:
        st.metric("Total Customers", f"{total_customers:,}", f"{len(sales_df)} orders")
    with col3:
        st.metric("Avg Daily Revenue", f"${avg_order_value:,.0f}")
    with col4:
        st.metric("Conversion Rate", f"{conversion_rate:.1f}%", "+2.3% vs last period")
    
    st.markdown("---")
    
    # Charts Row
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.subheader("Revenue Over Time")
        daily_sales = sales_df.groupby('date')['amount'].sum().reset_index()
        fig = px.line(daily_sales, x='date', y='amount', 
                      labels={'amount': 'Revenue ($)', 'date': 'Date'})
        fig.update_layout(height=350, margin=dict(l=20, r=20))
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        st.subheader("Sales by Category")
        category_sales = sales_df.groupby('product_category')['amount'].sum()
        fig = px.pie(values=category_sales.values, names=category_sales.index,
                     hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    
    # Customer Segment Distribution
    st.subheader("Customer Segments")
    col1, col2 = st.columns(2)
    
    with col1:
        segment_counts = customers_df['segment'].value_counts()
        fig = px.bar(x=segment_counts.index, y=segment_counts.values,
                     labels={'x': 'Segment', 'y': 'Count'},
                     color=segment_counts.index)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        segment_value = customers_df.groupby('segment')['lifetime_value'].mean()
        fig = px.bar(x=segment_value.index, y=segment_value.values,
                     labels={'x': 'Segment', 'y': 'Avg Lifetime Value ($)'},
                     color=segment_value.index)
        st.plotly_chart(fig, use_container_width=True)

def show_forecasting(sales_df):
    """Sales forecasting with trend analysis."""
    st.title("📈 Sales Forecasting")
    
    # Prepare data
    daily_sales = sales_df.groupby('date')['amount'].sum().reset_index()
    daily_sales['date'] = pd.to_datetime(daily_sales['date'])
    daily_sales['days'] = (daily_sales['date'] - daily_sales['date'].min()).dt.days
    
    # Forecast period selector
    col1, col2 = st.columns([1, 3])
    with col1:
        forecast_days = st.slider("Forecast Days", 7, 90, 30)
    
    # Train model
    X = daily_sales['days'].values.reshape(-1, 1)
    y = daily_sales['amount'].values
    
    # Linear regression
    lr = LinearRegression()
    lr.fit(X, y)
    
    # Predict future
    future_days = np.arange(X.max() + 1, X.max() + 1 + forecast_days).reshape(-1, 1)
    future_dates = [daily_sales['date'].max() + timedelta(days=i+1) for i in range(forecast_days)]
    predictions = lr.predict(future_days)
    
    # Create forecast dataframe
    forecast_df = pd.DataFrame({
        'date': future_dates,
        'predicted_revenue': predictions
    })
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    historical_mean = daily_sales['amount'].mean()
    forecast_mean = predictions.mean()
    trend = "Up" if lr.coef_[0] > 0 else "Down"
    
    with col1:
        st.metric("Historical Avg", f"${historical_mean:,.0f}/day")
    with col2:
        st.metric("Forecast Avg", f"${forecast_mean:,.0f}/day")
    with col3:
        st.metric("Trend", trend, f"{lr.coef_[0]:.1f}/day")
    
    # Combined chart
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Historical
    fig.add_trace(go.Scatter(
        x=daily_sales['date'], y=y, name='Historical',
        line=dict(color='#667eea')
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast_df['date'], y=predictions, name='Forecast',
        line=dict(color='#f97316', dash='dash')
    ))
    
    # Add trend line
    trend_line = lr.predict(X)
    fig.add_trace(go.Scatter(
        x=daily_sales['date'], y=trend_line, name='Trend',
        line=dict(color='#22c55e', dash='dot')
    ))
    
    fig.update_layout(
        title='Revenue Forecast',
        xaxis_title='Date',
        yaxis_title='Revenue ($)',
        height=450,
        hovermode='x unified'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Forecast table
    st.subheader("Forecast Details")
    forecast_df['predicted_revenue'] = forecast_df['predicted_revenue'].round(0)
    st.dataframe(forecast_df.head(15), use_container_width=True)
    
    # Model insights
    st.markdown("---")
    st.subheader("📋 Forecast Insights")
    
    r_squared = lr.score(X, y)
    total_forecast = predictions.sum()
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"**Model Accuracy (R²):** {r_squared:.2%}")
        st.info(f"**Total Forecast Revenue:** ${total_forecast:,.0f}")
    with col2:
        st.info(f"**Daily Growth Rate:** {lr.coef_[0]:.2f}/day")
        st.info(f"**Best Day Forecast:** {forecast_df['predicted_revenue'].max():,.0f}")

def show_customer_analytics(customers_df, sales_df):
    """Customer analytics with segmentation."""
    st.title("👥 Customer Analytics")
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        premium = len(customers_df[customers_df['segment'] == 'Premium'])
        st.metric("Premium Customers", premium)
    with col2:
        avg_ltv = customers_df['lifetime_value'].mean()
        st.metric("Avg Lifetime Value", f"${avg_ltv:,.0f}")
    with col3:
        avg_churn = customers_df['churn_probability'].mean()
        st.metric("Avg Churn Risk", f"{avg_churn:.1%}")
    with col4:
        repeat_rate = len(customers_df[customers_df['total_purchases'] > 1]) / len(customers_df)
        st.metric("Repeat Purchase Rate", f"{repeat_rate:.1%}")
    
    st.markdown("---")
    
    # Customer analysis tabs
    tab1, tab2, tab3 = st.tabs(["Segment Analysis", "RFM Analysis", "Churn Risk"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Customer Segments")
            segment_stats = customers_df.groupby('segment').agg({
                'customer_id': 'count',
                'lifetime_value': ['mean', 'sum'],
                'churn_probability': 'mean'
            }).round(2)
            segment_stats.columns = ['Count', 'Avg LTV', 'Total LTV', 'Avg Churn']
            st.dataframe(segment_stats, use_container_width=True)
        
        with col2:
            st.subheader("LTV by Segment")
            fig = px.box(customers_df, x='segment', y='lifetime_value',
                        color='segment', title='Lifetime Value Distribution')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("RFM Analysis (Recency, Frequency, Monetary)")
        
        # Calculate RFM
        customers_with_sales = customers_df.copy()
        
        # Recency: days since last purchase
        customers_with_sales['recency'] = (datetime.now() - customers_with_sales['last_purchase_date']).dt.days
        
        # Frequency: total purchases
        customers_with_sales['frequency'] = customers_with_sales['total_purchases']
        
        # Monetary: lifetime value
        customers_with_sales['monetary'] = customers_with_sales['lifetime_value']
        
        # RFM Score (1-5 scale)
        customers_with_sales['R_score'] = pd.cut(customers_with_sales['recency'], bins=5, labels=[5,4,3,2,1])
        customers_with_sales['F_score'] = pd.cut(customers_with_sales['frequency'], bins=5, labels=[1,2,3,4,5])
        customers_with_sales['M_score'] = pd.cut(customers_with_sales['monetary'], bins=5, labels=[1,2,3,4,5])
        
        customers_with_sales['RFM_score'] = (
            customers_with_sales['R_score'].astype(int) + 
            customers_with_sales['F_score'].astype(int) + 
            customers_with_sales['M_score'].astype(int)
        )
        
        # Segment customers
        def rfm_segment(row):
            if row['RFM_score'] >= 13:
                return 'Champions'
            elif row['RFM_score'] >= 10:
                return 'Loyal'
            elif row['RFM_score'] >= 7:
                return 'Potential'
            elif row['RFM_score'] >= 4:
                return 'At Risk'
            else:
                return 'Lost'
        
        customers_with_sales['rfm_segment'] = customers_with_sales.apply(rfm_segment, axis=1)
        
        col1, col2 = st.columns(2)
        with col1:
            segment_counts = customers_with_sales['rfm_segment'].value_counts()
            fig = px.pie(values=segment_counts.values, names=segment_counts.index,
                        title='RFM Segments')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.dataframe(customers_with_sales[['customer_id', 'RFM_score', 'rfm_segment']].head(20),
                        use_container_width=True)
    
    with tab3:
        st.subheader("Churn Risk Analysis")
        
        # Risk distribution
        fig = px.histogram(customers_df, x='churn_probability', nbins=20,
                          title='Churn Probability Distribution')
        st.plotly_chart(fig, use_container_width=True)
        
        # High risk customers
        high_risk = customers_df[customers_df['churn_probability'] > 0.3]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("High Risk Customers", len(high_risk), f"{len(high_risk)/len(customers_df):.1%} of total")
        with col2:
            avg_risk_ltv = high_risk['lifetime_value'].mean() if len(high_risk) > 0 else 0
            st.metric("High Risk Avg LTV", f"${avg_risk_ltv:,.0f}")
        
        if len(high_risk) > 0:
            st.dataframe(high_risk[['customer_id', 'segment', 'lifetime_value', 
                                   'churn_probability', 'last_purchase_date']].head(10),
                        use_container_width=True)

def show_funnel_analyzer(funnel_df, sales_df):
    """Funnel analysis with conversion metrics."""
    st.title("🔄 Funnel Analyzer")
    
    # Overall metrics
    col1, col2, col3 = st.columns(3)
    
    top_of_funnel = funnel_df['users'].iloc[0]
    bottom_of_funnel = funnel_df['users'].iloc[-1]
    overall_conversion = (bottom_of_funnel / top_of_funnel) * 100
    drop_off_rate = 100 - overall_conversion
    
    with col1:
        st.metric("Total Visitors", f"{top_of_funnel:,}")
    with col2:
        st.metric("Overall Conversion", f"{overall_conversion:.1f}%")
    with col3:
        st.metric("Drop-off Rate", f"{drop_off_rate:.1f}%")
    
    st.markdown("---")
    
    # Funnel visualization
    st.subheader("Conversion Funnel")
    
    fig = go.Figure(go.Funnel(
        y=funnel_df['stage'],
        x=funnel_df['users'],
        textinfo="value+percent previous",
        marker=dict(color=['#667eea', '#764ba2', '#f97316', '#22c55e', '#10b981'])
    ))
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Stage-by-stage analysis
    st.subheader("Stage Analysis")
    
    funnel_analysis = funnel_df.copy()
    funnel_analysis['dropoff'] = funnel_analysis['users'].shift(1) - funnel_analysis['users']
    funnel_analysis['dropoff_rate'] = ((funnel_analysis['users'].shift(1) - funnel_analysis['users']) / 
                                        funnel_analysis['users'].shift(1) * 100).round(1)
    funnel_analysis['dropoff'] = funnel_analysis['dropoff'].fillna(0).astype(int)
    
    st.dataframe(funnel_analysis, use_container_width=True)
    
    # Drop-off chart
    fig = px.bar(
        x=funnel_analysis['stage'][1:], 
        y=funnel_analysis['dropoff_rate'][1:],
        labels={'x': 'Stage', 'y': 'Drop-off Rate (%)'},
        color=funnel_analysis['dropoff_rate'][1:],
        title='Drop-off Rate by Stage'
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Insights
    st.markdown("---")
    st.subheader("📋 Funnel Insights")
    
    worst_stage_idx = funnel_analysis['dropoff_rate'][1:].idxmax()
    worst_stage = funnel_analysis.loc[worst_stage_idx, 'stage']
    worst_rate = funnel_analysis.loc[worst_stage_idx, 'dropoff_rate']
    
    col1, col2 = st.columns(2)
    with col1:
        st.warning(f"**Critical Stage:** {worst_stage} ({worst_rate:.1f}% drop-off)")
        st.info(f"**Biggest Loss:** {funnel_analysis['dropoff'].max():,} users at one stage")
    with col2:
        st.success(f"**Best Stage:** Checkout to Purchase (smallest drop-off)")
        st.info(f"**Potential Gain:** {int(top_of_funnel * 0.05):,} more purchases if 5% improved")

if __name__ == "__main__":
    main()
