# Stock Market Direction Analysis Using Machine Learning

## Project Overview

This project explores whether short-term stock market direction (up or down) can be predicted using machine learning models and basic technical indicators. Using historical S&P 500 ETF (SPY) data, I built a time-series classification pipeline to evaluate the predictive power of commonly used financial features.

The goal is not to build a trading system, but to analyze whether meaningful predictive signals exist in market data from a data science perspective.

---

##  Models Used

- Logistic Regression (baseline linear model)
- XGBoost Classifier (non-linear model)

---

##  Key Findings

- Model performance is close to random baseline (~0.5 ROC-AUC)
- Technical indicators alone do not provide strong predictive signal for short-term market direction
- Features exhibit high correlation and redundancy
- Market behavior at daily frequency remains highly noisy and difficult to predict

---

## Conclusion

This project demonstrates the challenges of applying machine learning to financial time-series data. Despite feature engineering and multiple models, predictive performance remains close to baseline, highlighting the limitations of using simple technical indicators for short-term market prediction.

The main outcome is not predictive success, but a better understanding of time-series evaluation, feature engineering, and the importance of avoiding data leakage.

---

##  Tools & Libraries

- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- XGBoost
- yfinance

