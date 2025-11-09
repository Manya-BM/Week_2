# 🔋 EV Price Predictor Pro - Week 2 Enhanced Edition

A **Machine Learning + Streamlit** web application that predicts the **price of Electric Vehicles (EVs)** based on their technical specifications. This is an enhanced version with a modern UI, advanced visualizations, and improved user experience.

## 🚗 Overview

This project demonstrates how machine learning can be used to estimate the price of electric vehicles by analyzing important performance and design features. The model is trained on real-world EV specifications and deployed as an interactive web app using **Streamlit** with a beautiful, modern interface.

---

## ✨ Week 2 Enhancements

### 🎨 UI/UX Improvements
- **Modern Gradient Design**: Beautiful color schemes and gradients throughout the app
- **Interactive Navigation**: Multi-page layout with sidebar navigation
- **Responsive Layout**: Wide layout optimized for better viewing experience
- **Enhanced Cards**: Styled metric cards and prediction displays
- **Custom CSS**: Professional styling with animations and hover effects

### 📊 Advanced Features
- **Data Analysis Dashboard**: Comprehensive data exploration tools
- **Interactive Visualizations**: Plotly charts for better data insights
- **Model Performance Metrics**: Detailed model evaluation and statistics
- **Feature Correlation Analysis**: Heatmaps and correlation matrices
- **Price Comparison Charts**: Visual comparisons with dataset statistics

### 🚀 New Pages
1. **Home**: Overview with key metrics and quick start guide
2. **Data Analysis**: Interactive data exploration and visualizations
3. **Model Info**: Model details, performance metrics, and feature analysis
4. **Predictions**: Enhanced prediction interface with visual feedback

---

## 🧠 Features

* Train a linear regression model using EV dataset (`EV_cars.csv`)
* Predict EV price based on input specs:  
   * 🔋 Battery Capacity (kWh)  
   * ⚡ Efficiency (Wh/km)  
   * ⚡ Fast Charging Power (kW)  
   * 🛣️ Range (km)  
   * 🏎️ Top Speed (km/h)  
   * 🚀 Acceleration (0–100 km/h)
* Interactive UI built with Streamlit
* Advanced data visualizations with Plotly
* Model performance analysis
* Works both locally and on Streamlit Cloud

---

## 📊 Tech Stack

* **Python 3.8+**
* **Pandas** - Data manipulation
* **NumPy** - Numerical computations
* **Scikit-learn** - Machine learning
* **Streamlit** - Web app deployment
* **Plotly** - Interactive visualizations

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Repository
```bash
git clone https://github.com/Manya-BM/Week-1.git
cd Week-1
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Prepare Dataset
Ensure you have `EV_cars.csv` in the project directory with the following columns:
- `Battery_Capacity_kWh`
- `Efficiency_Wh_per_km`
- `Fast_Charging_Power_kW`
- `Range_km`
- `Top_Speed_km_h`
- `Acceleration_0_100_km_h_sec`
- `Price_USD` (or similar price column)

### Step 4: Train the Model (Optional)
If you don't have a pre-trained model, train it first:
```bash
python train_model.py
```

This will create `ev_price_model.pkl` in the project directory.

### Step 5: Run the Application
```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

---

## 📖 Usage

1. **Navigate to Predictions Page**:** Use the sidebar to select "📈 Predictions"

2. **Enter EV Specifications:**
   - Battery Capacity (kWh)
   - Efficiency (Wh/km)
   - Fast Charging Power (kW)
   - Range (km)
   - Top Speed (km/h)
   - Acceleration (0-100 km/h in seconds)

3. **Click "Predict Price"**: Get instant price prediction

4. **View Results**: See predicted price with visual comparisons and input summary

5. **Explore Data**: Visit "Data Analysis" page to explore the dataset

6. **Check Model Info**: Visit "Model Info" page to see model performance metrics

---

## 📁 Project Structure

```
EV_prediction/
│
├── app.py                 # Main Streamlit application
├── train_model.py         # Model training script
├── ev_price_model.pkl     # Trained model (generated)
├── EV_cars.csv           # Dataset (required)
├── requirements.txt      # Python dependencies
├── README.md            # This file
└── .gitignore          # Git ignore file
```

---

## 🎯 Model Details

- **Algorithm**: Linear Regression
- **Features**: 6 technical specifications
- **Training**: Supervised learning
- **Evaluation**: R² Score, MAE, RMSE

---

## 📈 Future Enhancements (Week 3)

- 🤖 **AI Chatbot Integration**: Interactive chatbot for EV recommendations
- 📱 **Mobile Responsive Design**: Better mobile experience
- 🔄 **Model Comparison**: Compare multiple ML algorithms
- 📊 **Advanced Analytics**: More detailed insights and predictions
- 🌐 **API Integration**: RESTful API for predictions

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👤 Author

**Manya-BM**
- GitHub: [@Manya-BM](https://github.com/Manya-BM)

---

## 🙏 Acknowledgments

- Streamlit team for the amazing framework
- Scikit-learn for machine learning tools
- Plotly for interactive visualizations

---

## 📞 Support

If you encounter any issues or have questions, please open an issue on GitHub.

---

**Made with ❤️ for EV enthusiasts and data science learners**

