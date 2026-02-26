import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="House Price Prediction Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        text-align: center;
    }
    
    .header-title {
        color: white;
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .header-subtitle {
        color: rgba(255,255,255,0.95);
        font-size: 1.2rem;
        margin-top: 0.5rem;
    }
    
    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border: 1px solid #e9ecef;
        text-align: center;
        transition: all 0.3s ease;
        height: 100%;
    }
    
    .metric-card:hover {
        transform: translateY(-10px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.15);
    }
    
    .metric-icon {
        font-size: 3.5rem;
        margin-bottom: 1rem;
        filter: drop-shadow(0 4px 6px rgba(0,0,0,0.1));
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0.5rem 0;
        line-height: 1;
    }
    
    .metric-value-pink {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-value-blue {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-value-green {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .metric-label {
        font-size: 0.75rem;
        font-weight: 700;
        color: #6c757d;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 0.5rem;
    }
    
    /* Chart container */
    .chart-container {
        background: white;
        border-radius: 20px;
        padding: 1.5rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #e9ecef;
        margin-bottom: 1.5rem;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Remove Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Selectbox styling */
    .stSelectbox > div > div {
        background-color: white;
        border-radius: 10px;
        border: 2px solid #e9ecef;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Load and prepare data
@st.cache_data
def load_data():
    data = pd.read_csv('Real estate.csv')
    return data.dropna()

@st.cache_data
def prepare_data(data):
    target_col = 'Y house price of unit area'
    feature_cols = [col for col in data.columns if col not in ['No', target_col]]
    
    X = data[feature_cols]
    y = data[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_cols

@st.cache_resource
def train_models(X_train, X_train_scaled, y_train):
    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    
    # Gradient Boosting
    gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    gb_model.fit(X_train, y_train)
    
    return lr_model, gb_model

def calculate_metrics(y_test, predictions):
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)
    return mae, rmse, r2

# Main app
def main():
    # Header
    st.markdown("""
    <div class="header-container">
        <h1 class="header-title">🏠 House Price Prediction Dashboard</h1>
        <p class="header-subtitle">Advanced Machine Learning Analytics for Real Estate Pricing</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Load data
    data = load_data()
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, feature_cols = prepare_data(data)
    lr_model, gb_model = train_models(X_train, X_train_scaled, y_train)
    
    # Sidebar
    with st.sidebar:
        st.markdown("### 🎯 Model Selection")
        model_choice = st.selectbox(
            "Choose Prediction Model",
            ["Gradient Boosting (Recommended)", "Linear Regression"],
            index=0
        )
        
        st.markdown("---")
        st.markdown("### 📊 Dataset Info")
        st.info(f"""
        **Total Samples:** {len(data)}  
        **Features:** {len(feature_cols)}  
        **Training Set:** {len(X_train)}  
        **Test Set:** {len(X_test)}
        """)
        
        st.markdown("---")
        st.markdown("### 📈 Features")
        for i, feature in enumerate(feature_cols, 1):
            st.markdown(f"{i}. {feature}")
    
    # Get predictions based on model choice
    if "Gradient Boosting" in model_choice:
        predictions = gb_model.predict(X_test)
        model_name = "Gradient Boosting"
        model_obj = gb_model
    else:
        predictions = lr_model.predict(X_test_scaled)
        model_name = "Linear Regression"
        model_obj = lr_model
    
    mae, rmse, r2 = calculate_metrics(y_test, predictions)
    
    # Metrics Cards
    st.markdown("### 📊 Model Performance Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">💰</div>
            <div class="metric-value metric-value-pink">${mae:,.2f}</div>
            <div class="metric-label">Mean Absolute Error</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">📊</div>
            <div class="metric-value metric-value-blue">${rmse:,.2f}</div>
            <div class="metric-label">Root Mean Squared Error</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-icon">🎯</div>
            <div class="metric-value metric-value-green">{r2:.4f}</div>
            <div class="metric-label">R² Score (Accuracy)</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts Row 1
    st.markdown("### 📈 Prediction Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        # Predicted vs Actual
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=y_test,
            y=predictions,
            mode='markers',
            name='Predictions',
            marker=dict(
                size=12,
                color=predictions,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Predicted<br>Price", thickness=15),
                line=dict(width=0.5, color='white'),
                opacity=0.8
            ),
            hovertemplate='<b>Actual:</b> $%{x:.2f}<br><b>Predicted:</b> $%{y:.2f}<extra></extra>'
        ))
        fig_scatter.add_trace(go.Scatter(
            x=[y_test.min(), y_test.max()],
            y=[y_test.min(), y_test.max()],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='#e74c3c', dash='dash', width=3),
            hoverinfo='skip'
        ))
        fig_scatter.update_layout(
            title=f'<b>{model_name}</b>: Predicted vs Actual Prices',
            xaxis_title='<b>Actual Price ($)</b>',
            yaxis_title='<b>Predicted Price ($)</b>',
            hovermode='closest',
            plot_bgcolor='#f8f9fa',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            height=450,
            showlegend=True,
            legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.9)', bordercolor='#dee2e6', borderwidth=1)
        )
        st.plotly_chart(fig_scatter, width='stretch')
    
    with col2:
        # Residual Plot
        residuals = y_test - predictions
        fig_residual = go.Figure()
        fig_residual.add_trace(go.Scatter(
            x=predictions,
            y=residuals,
            mode='markers',
            name='Residuals',
            marker=dict(
                size=12,
                color=np.abs(residuals),
                colorscale='RdYlGn_r',
                showscale=True,
                colorbar=dict(title="Absolute<br>Error", thickness=15),
                line=dict(width=0.5, color='white'),
                opacity=0.8
            ),
            hovertemplate='<b>Predicted:</b> $%{x:.2f}<br><b>Error:</b> $%{y:.2f}<extra></extra>'
        ))
        fig_residual.add_hline(
            y=0,
            line_dash="dash",
            line_color="#2c3e50",
            line_width=3,
            annotation_text="Zero Error Line",
            annotation_position="right"
        )
        fig_residual.update_layout(
            title=f'<b>{model_name}</b>: Residual Analysis',
            xaxis_title='<b>Predicted Price ($)</b>',
            yaxis_title='<b>Residuals ($)</b>',
            hovermode='closest',
            plot_bgcolor='#f8f9fa',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            height=450,
            showlegend=False
        )
        st.plotly_chart(fig_residual, width='stretch')
    
    # Charts Row 2
    st.markdown("### 🔍 Feature Analysis & Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        # Feature Importance
        if "Gradient Boosting" in model_choice:
            importance_df = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': gb_model.feature_importances_
            }).sort_values('Importance', ascending=True).tail(10)
            
            fig_importance = go.Figure(go.Bar(
                x=importance_df['Importance'],
                y=importance_df['Feature'],
                orientation='h',
                marker=dict(
                    color=importance_df['Importance'],
                    colorscale='Viridis',
                    line=dict(color='white', width=1)
                ),
                hovertemplate='<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>'
            ))
            fig_importance.update_layout(
                title='<b>🔍 Top 10 Feature Importance</b>',
                xaxis_title='<b>Importance Score</b>',
                yaxis_title='<b>Feature</b>',
                plot_bgcolor='#f8f9fa',
                paper_bgcolor='white',
                font=dict(family='Inter', size=12),
                height=450
            )
            st.plotly_chart(fig_importance, width='stretch')
        else:
            st.info("📊 Feature importance is only available for Gradient Boosting model. Please select Gradient Boosting from the sidebar to view feature importance.")
    
    with col2:
        # Price Distribution
        fig_dist = go.Figure()
        fig_dist.add_trace(go.Histogram(
            x=y_test,
            name='Actual',
            marker=dict(color='#667eea', line=dict(color='white', width=1)),
            opacity=0.75,
            hovertemplate='<b>Actual Price</b><br>Range: $%{x}<br>Count: %{y}<extra></extra>'
        ))
        fig_dist.add_trace(go.Histogram(
            x=predictions,
            name='Predicted',
            marker=dict(color='#764ba2', line=dict(color='white', width=1)),
            opacity=0.75,
            hovertemplate='<b>Predicted Price</b><br>Range: $%{x}<br>Count: %{y}<extra></extra>'
        ))
        fig_dist.update_layout(
            title='<b>📈 Price Distribution: Actual vs Predicted</b>',
            xaxis_title='<b>Price ($)</b>',
            yaxis_title='<b>Frequency</b>',
            barmode='overlay',
            plot_bgcolor='#f8f9fa',
            paper_bgcolor='white',
            font=dict(family='Inter', size=12),
            height=450,
            legend=dict(x=0.98, y=0.98, xanchor='right', bgcolor='rgba(255,255,255,0.9)', bordercolor='#dee2e6', borderwidth=1)
        )
        st.plotly_chart(fig_dist, width='stretch')
    
    # Additional Statistics
    st.markdown("### 📋 Detailed Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Min Actual Price", f"${y_test.min():.2f}")
        st.metric("Max Actual Price", f"${y_test.max():.2f}")
    
    with col2:
        st.metric("Mean Actual Price", f"${y_test.mean():.2f}")
        st.metric("Median Actual Price", f"${y_test.median():.2f}")
    
    with col3:
        st.metric("Min Prediction Error", f"${np.abs(residuals).min():.2f}")
        st.metric("Max Prediction Error", f"${np.abs(residuals).max():.2f}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #6c757d; padding: 2rem;'>
        <p style='font-size: 0.9rem;'>Built with ❤️ using Streamlit & Plotly | Machine Learning Model Performance Dashboard</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
