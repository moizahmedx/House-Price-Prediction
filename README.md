# House Price Prediction Project

Predict real estate prices per unit area using property features with Linear Regression and Gradient Boosting models.

## 📊 Dataset

Real Estate Price Prediction dataset with 414 samples and 6 features:
- Transaction date
- House age
- Distance to nearest MRT station
- Number of convenience stores
- Latitude & Longitude
- Target: House price of unit area

## ✨ Features

- Data preprocessing and feature scaling
- Two regression models: Linear Regression and Gradient Boosting
- Comprehensive evaluation with MAE, RMSE, and R² metrics
- Professional Streamlit dashboard with interactive visualizations
- Alternative Dash dashboard
- Static visualizations with Matplotlib/Seaborn

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Dashboard

**Streamlit Dashboard (Recommended):**
```bash
streamlit run streamlit_dashboard.py
# Or double-click: run_streamlit.bat
```

**Dash Dashboard (Alternative):**
```bash
python dashboard.py
# Then open: http://localhost:8050
```

**Model Training Only:**
```bash
python house_price_prediction.py
```

## 📈 Model Performance

### Gradient Boosting (Best Model)
- **MAE:** $3.91 per unit area
- **RMSE:** $5.85 per unit area
- **R² Score:** 0.7963 (79.63% variance explained)

### Linear Regression
- **MAE:** $5.31 per unit area
- **RMSE:** $7.31 per unit area
- **R² Score:** 0.6811 (68.11% variance explained)

## 🎨 Dashboard Features

### Streamlit Dashboard
- ✅ Modern gradient header
- ✅ Interactive sidebar with model selection
- ✅ Beautiful metric cards with hover effects
- ✅ 4 interactive Plotly charts
- ✅ Real-time model switching
- ✅ Detailed statistics section
- ✅ Mobile responsive design

### Dash Dashboard
- ✅ Professional layout
- ✅ Interactive Plotly charts
- ✅ Model comparison dropdown
- ✅ Metric cards with gradients

## 📁 Project Structure

```
├── streamlit_dashboard.py    # Streamlit dashboard (Recommended)
├── dashboard.py               # Dash dashboard (Alternative)
├── house_price_prediction.py # Model training script
├── run_streamlit.bat          # Windows launcher
├── run_analysis.py            # Complete analysis script
├── Real estate.csv            # Dataset
├── requirements.txt           # Dependencies
├── README.md                  # This file
└── START_HERE.txt             # Quick reference guide
```

## 🔧 Troubleshooting

### Port Already in Use

**Streamlit:**
```bash
streamlit run streamlit_dashboard.py --server.port 8502
```

**Dash:**
Edit `dashboard.py` and change:
```python
dashboard.run(port=8051)
```

### Module Not Found
```bash
pip install streamlit plotly dash pandas scikit-learn matplotlib seaborn
```

## 📊 Visualizations

The project generates:
- `model_evaluation.png` - Predicted vs Actual & Residual plots
- `feature_importance.png` - Top 10 feature importance chart

## 🎯 Key Insights

1. Gradient Boosting outperforms Linear Regression by ~26% in MAE
2. R² Score of 0.7963 indicates the model explains nearly 80% of price variance
3. Location features (latitude, longitude, MRT distance) are strong predictors
4. Low RMSE suggests predictions are generally close to actual values

## 💡 Usage Tips

- Use Streamlit dashboard for quick exploration and presentations
- Use Dash dashboard for production deployments
- Switch between models to compare performance
- Hover over charts for detailed information
- Check feature importance to understand key price drivers

## 🚀 Next Steps

1. Feature engineering (create new features)
2. Hyperparameter tuning (GridSearchCV)
3. Try other models (Random Forest, XGBoost, Neural Networks)
4. Cross-validation for robust evaluation
5. Deploy model (save with pickle/joblib)

## 📝 License

This project is for educational purposes.

## 🤝 Contributing

Feel free to fork, improve, and submit pull requests!

---

**Built with ❤️ using Python, Streamlit, Plotly, and Machine Learning**
