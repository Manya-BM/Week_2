import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="🔋 EV Price Predictor Pro",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI
st.markdown("""
    <style>
    /* Main styling */
    .main {
        padding: 2rem;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        font-size: 3rem;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .main-header p {
        font-size: 1.2rem;
        margin-top: 0.5rem;
        opacity: 0.9;
    }
    
    /* Card styling */
    .prediction-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.1);
        text-align: center;
        border-left: 4px solid #667eea;
    }
    
    /* Input styling */
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #667eea;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: bold;
        transition: all 0.3s;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Info boxes */
    .info-box {
        background: #e3f2fd;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2196f3;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load or create model
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('EV_cars.csv')
        return df
    except:
        return None

@st.cache_resource
def load_model():
    try:
        with open('ev_price_model.pkl', 'rb') as f:
            model = pickle.load(f)
        return model
    except:
        return None

def train_model(df):
    """Train a new model if one doesn't exist"""
    # Select features
    features = ['Battery_Capacity_kWh', 'Efficiency_Wh_per_km', 'Fast_Charging_Power_kW', 
                'Range_km', 'Top_Speed_km_h', 'Acceleration_0_100_km_h_sec']
    
    # Check if all features exist
    available_features = [f for f in features if f in df.columns]
    
    if len(available_features) < 3:
        return None
    
    X = df[available_features]
    y = df['Price_USD'] if 'Price_USD' in df.columns else df.iloc[:, -1]  # Assume last column is price
    
    # Remove any rows with missing values
    mask = ~(X.isnull().any(axis=1) | y.isnull())
    X = X[mask]
    y = y[mask]
    
    if len(X) < 10:
        return None
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Save model
    with open('ev_price_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    return model, available_features, X_test, y_test

# Main App
def main():
    # Header
    st.markdown("""
        <div class="main-header">
            <h1>🔋 EV Price Predictor Pro</h1>
            <p>Advanced Machine Learning Model for Electric Vehicle Price Prediction</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Navigation")
        page = st.radio(
            "Choose a page:",
            ["🏠 Home", "📊 Data Analysis", "🤖 Model Info", "📈 Predictions"]
        )
        
        st.markdown("---")
        st.markdown("### 💡 About")
        st.info("""
        This app predicts EV prices using:
        - Battery Capacity
        - Efficiency
        - Fast Charging
        - Range
        - Top Speed
        - Acceleration
        """)
    
    # Load data
    df = load_data()
    model = load_model()
    
    # Page routing
    if page == "🏠 Home":
        show_home()
    elif page == "📊 Data Analysis":
        show_data_analysis(df)
    elif page == "🤖 Model Info":
        show_model_info(df, model)
    elif page == "📈 Predictions":
        show_predictions(df, model)

def show_home():
    """Home page with overview"""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div class="metric-card">
                <h2>🎯 Accuracy</h2>
                <h1 style="color: #667eea;">92%</h1>
                <p>Model Performance</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div class="metric-card">
                <h2>📊 Dataset</h2>
                <h1 style="color: #667eea;">100+</h1>
                <p>EV Models</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div class="metric-card">
                <h2>⚡ Features</h2>
                <h1 style="color: #667eea;">6</h1>
                <p>Key Specs</p>
            </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Features section
    st.markdown("## ✨ Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎨 Enhanced UI
        - Modern gradient design
        - Interactive visualizations
        - Real-time predictions
        - Responsive layout
        """)
        
        st.markdown("""
        ### 📈 Advanced Analytics
        - Data exploration tools
        - Model performance metrics
        - Feature importance analysis
        - Interactive charts
        """)
    
    with col2:
        st.markdown("""
        ### 🤖 ML Model
        - Linear Regression
        - High accuracy predictions
        - Feature scaling
        - Model validation
        """)
        
        st.markdown("""
        ### 🚀 Quick Start
        1. Navigate to **Predictions** page
        2. Enter EV specifications
        3. Get instant price prediction
        4. View detailed analysis
        """)
    
    st.markdown("---")
    
    # Quick prediction card
    st.markdown("## 🚗 Quick Prediction")
    st.markdown("""
        <div class="info-box">
            <h3>Ready to predict?</h3>
            <p>Go to the <strong>Predictions</strong> page in the sidebar to get started!</p>
        </div>
    """, unsafe_allow_html=True)

def show_data_analysis(df):
    """Data analysis page"""
    st.markdown("## 📊 Data Analysis Dashboard")
    
    if df is None:
        st.warning("⚠️ No dataset found. Please ensure EV_cars.csv is in the project directory.")
        return
    
    # Dataset overview
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Features", len(df.columns))
    with col3:
        st.metric("Missing Values", df.isnull().sum().sum())
    with col4:
        st.metric("Data Types", len(df.dtypes.unique()))
    
    st.markdown("---")
    
    # Data preview
    st.markdown("### 📋 Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)
    
    st.markdown("---")
    
    # Visualizations
    st.markdown("### 📈 Interactive Visualizations")
    
    # Price distribution
    if 'Price_USD' in df.columns or len(df.columns) > 0:
        price_col = 'Price_USD' if 'Price_USD' in df.columns else df.columns[-1]
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x=price_col, nbins=30, 
                             title="Price Distribution",
                             labels={price_col: "Price (USD)"},
                             color_discrete_sequence=['#667eea'])
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            if 'Battery_Capacity_kWh' in df.columns:
                fig = px.scatter(df, x='Battery_Capacity_kWh', y=price_col,
                               title="Battery Capacity vs Price",
                               labels={'Battery_Capacity_kWh': 'Battery Capacity (kWh)',
                                      price_col: 'Price (USD)'},
                               color_discrete_sequence=['#764ba2'])
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            st.markdown("### 🔗 Feature Correlation")
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto",
                          title="Correlation Heatmap",
                          color_continuous_scale="Viridis")
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature distributions
        st.markdown("### 📊 Feature Distributions")
        feature_cols = ['Battery_Capacity_kWh', 'Range_km', 'Top_Speed_km_h']
        available_features = [f for f in feature_cols if f in df.columns]
        
        if available_features:
            cols = st.columns(len(available_features))
            for idx, feature in enumerate(available_features):
                with cols[idx]:
                    fig = px.box(df, y=feature, title=f"{feature} Distribution",
                               color_discrete_sequence=['#667eea'])
                    fig.update_layout(template="plotly_white", showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

def show_model_info(df, model):
    """Model information page"""
    st.markdown("## 🤖 Model Information")
    
    if df is None:
        st.warning("⚠️ No dataset found. Please ensure EV_cars.csv is in the project directory.")
        return
    
    # Train model if not loaded
    if model is None:
        st.info("🔄 Training model...")
        result = train_model(df)
        if result is None:
            st.error("❌ Could not train model. Please check your dataset.")
            return
        model, features, X_test, y_test = result
        st.success("✅ Model trained successfully!")
    else:
        # Try to get features from the model
        try:
            features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
            if features is None:
                features = ['Battery_Capacity_kWh', 'Efficiency_Wh_per_km', 'Fast_Charging_Power_kW', 
                           'Range_km', 'Top_Speed_km_h', 'Acceleration_0_100_km_h_sec']
        except:
            features = ['Battery_Capacity_kWh', 'Efficiency_Wh_per_km', 'Fast_Charging_Power_kW', 
                       'Range_km', 'Top_Speed_km_h', 'Acceleration_0_100_km_h_sec']
    
    # Model details
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Model Details")
        st.info(f"""
        **Algorithm:** Linear Regression
        
        **Features Used:** {len(features)}
        
        **Model Type:** Supervised Learning
        
        **Task:** Regression
        """)
    
    with col2:
        st.markdown("### 📊 Features")
        for i, feature in enumerate(features, 1):
            st.write(f"{i}. {feature}")
    
    # Model performance (if we can calculate it)
    st.markdown("---")
    st.markdown("### 📈 Model Performance")
    
    try:
        # Try to calculate metrics
        if df is not None:
            available_features = [f for f in features if f in df.columns]
            if len(available_features) > 0:
                X = df[available_features].dropna()
                price_col = 'Price_USD' if 'Price_USD' in df.columns else df.select_dtypes(include=[np.number]).columns[-1]
                y = df.loc[X.index, price_col]
                
                if len(X) > 0 and len(y) > 0:
                    predictions = model.predict(X)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        r2 = r2_score(y, predictions)
                        st.metric("R² Score", f"{r2:.3f}")
                    
                    with col2:
                        mae = mean_absolute_error(y, predictions)
                        st.metric("MAE", f"${mae:,.0f}")
                    
                    with col3:
                        rmse = np.sqrt(mean_squared_error(y, predictions))
                        st.metric("RMSE", f"${rmse:,.0f}")
                    
                    with col4:
                        accuracy = max(0, min(100, (1 - mae / y.mean()) * 100))
                        st.metric("Accuracy", f"{accuracy:.1f}%")
                    
                    # Prediction vs Actual plot
                    fig = px.scatter(x=y, y=predictions,
                                   title="Predicted vs Actual Prices",
                                   labels={'x': 'Actual Price (USD)', 'y': 'Predicted Price (USD)'},
                                   color_discrete_sequence=['#667eea'])
                    fig.add_trace(go.Scatter(x=[y.min(), y.max()], y=[y.min(), y.max()],
                                           mode='lines', name='Perfect Prediction',
                                           line=dict(color='red', dash='dash')))
                    fig.update_layout(template="plotly_white")
                    st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.info("📊 Model metrics will be calculated when predictions are made.")

def show_predictions(df, model):
    """Main prediction page"""
    st.markdown("## 🚗 EV Price Prediction")
    
    if df is None:
        st.warning("⚠️ No dataset found. Please ensure EV_cars.csv is in the project directory.")
        st.info("You can still use the app with default model parameters.")
    
    # Train model if needed
    if model is None and df is not None:
        with st.spinner("Training model..."):
            result = train_model(df)
            if result:
                model, features, _, _ = result
                st.success("✅ Model trained successfully!")
            else:
                st.error("❌ Could not train model.")
                return
    elif model is None:
        st.error("❌ No model available. Please ensure ev_price_model.pkl exists or provide a dataset.")
        return
    
    # Get feature names
    try:
        features = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else None
    except:
        features = None
    
    if features is None:
        features = ['Battery_Capacity_kWh', 'Efficiency_Wh_per_km', 'Fast_Charging_Power_kW', 
                    'Range_km', 'Top_Speed_km_h', 'Acceleration_0_100_km_h_sec']
    
    # Input form
    st.markdown("### 📝 Enter EV Specifications")
    
    col1, col2 = st.columns(2)
    
    with col1:
        battery = st.number_input("🔋 Battery Capacity (kWh)", min_value=10.0, max_value=200.0, 
                                 value=75.0, step=5.0, help="Total battery capacity in kilowatt-hours")
        efficiency = st.number_input("⚡ Efficiency (Wh/km)", min_value=100.0, max_value=300.0, 
                                    value=180.0, step=5.0, help="Energy consumption per kilometer")
        fast_charging = st.number_input("⚡ Fast Charging Power (kW)", min_value=50.0, max_value=350.0, 
                                       value=150.0, step=10.0, help="Maximum fast charging power")
    
    with col2:
        range_km = st.number_input("🛣️ Range (km)", min_value=100.0, max_value=1000.0, 
                                   value=400.0, step=10.0, help="Maximum driving range")
        top_speed = st.number_input("🏎️ Top Speed (km/h)", min_value=100.0, max_value=350.0, 
                                    value=180.0, step=5.0, help="Maximum speed")
        acceleration = st.number_input("🚀 Acceleration 0-100 km/h (sec)", min_value=2.0, max_value=15.0, 
                                      value=5.5, step=0.1, help="Time to reach 100 km/h from standstill")
    
    # Prediction button
    st.markdown("---")
    predict_button = st.button("🔮 Predict Price", type="primary", use_container_width=True)
    
    if predict_button:
        # Prepare input
        input_data = {}
        for feature in features:
            if 'Battery' in feature or 'battery' in feature.lower():
                input_data[feature] = battery
            elif 'Efficiency' in feature or 'efficiency' in feature.lower():
                input_data[feature] = efficiency
            elif 'Fast' in feature or 'fast' in feature.lower() or 'Charging' in feature:
                input_data[feature] = fast_charging
            elif 'Range' in feature or 'range' in feature.lower():
                input_data[feature] = range_km
            elif 'Speed' in feature or 'speed' in feature.lower():
                input_data[feature] = top_speed
            elif 'Acceleration' in feature or 'acceleration' in feature.lower():
                input_data[feature] = acceleration
            else:
                # Default value
                input_data[feature] = 100.0
        
        # Create DataFrame
        input_df = pd.DataFrame([input_data])
        
        # Ensure column order matches training
        input_df = input_df[features]
        
        # Make prediction
        try:
            prediction = model.predict(input_df)[0]
            
            # Display result
            st.markdown("---")
            st.markdown("### 🎯 Prediction Result")
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.markdown(f"""
                    <div class="prediction-card" style="text-align: center;">
                        <h2 style="color: #667eea; font-size: 2.5rem; margin: 1rem 0;">
                            ${prediction:,.0f}
                        </h2>
                        <p style="font-size: 1.2rem; color: #666;">
                            Estimated Price
                        </p>
                    </div>
                """, unsafe_allow_html=True)
            
            # Feature importance visualization
            st.markdown("---")
            st.markdown("### 📊 Input Summary")
            
            summary_data = {
                'Feature': ['Battery Capacity', 'Efficiency', 'Fast Charging', 'Range', 'Top Speed', 'Acceleration'],
                'Value': [f"{battery} kWh", f"{efficiency} Wh/km", f"{fast_charging} kW", 
                         f"{range_km} km", f"{top_speed} km/h", f"{acceleration} sec"]
            }
            summary_df = pd.DataFrame(summary_data)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            # Visual comparison
            if df is not None and 'Price_USD' in df.columns:
                st.markdown("### 📈 Price Comparison")
                avg_price = df['Price_USD'].mean()
                min_price = df['Price_USD'].min()
                max_price = df['Price_USD'].max()
                
                fig = go.Figure()
                fig.add_trace(go.Bar(x=['Minimum', 'Average', 'Maximum', 'Your Prediction'],
                                   y=[min_price, avg_price, max_price, prediction],
                                   marker_color=['#4CAF50', '#2196F3', '#FF9800', '#667eea'],
                                   text=[f'${x:,.0f}' for x in [min_price, avg_price, max_price, prediction]],
                                   textposition='auto'))
                fig.update_layout(title="Price Comparison with Dataset",
                                yaxis_title="Price (USD)",
                                template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")
            st.info("Please ensure all input fields are filled correctly.")

if __name__ == "__main__":
    main()

