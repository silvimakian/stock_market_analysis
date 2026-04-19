import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier
data=yf.download("SPY", start="2015-01-01", end="2025-01-01")


data.columns=data.columns.droplevel(1)
data=data.reset_index()

data.isnull().sum()
data.duplicated().sum()
#no null or dupliacted values

#sorting data by time
data=data.sort_values("Date")

#defining the target 
data['target']=(data['Close'].shift(-1)>data['Close']).astype(int)

#defining price change from yesterday(percentage change=(today-yesterday)/yesterday)
data['Change']=data['Close'].pct_change()

#detecting changes by calculating averages of the last 5 10 days and votaility ( how chaotic the price moves)
data['AVG_5']=data['Close'].rolling(5).mean()
data['AVG_10']=data['Close'].rolling(10).mean()
data["Volatility"] = data["Change"].rolling(10).std()

#since we will now have null values ( eg first 9 days can not have avg_10 so null) we remove them
data=data.dropna()

data.describe()
data.info()

plt.plot(data['Date'], data['Close'])
plt.title("Closing price over time")
plt.show()

plt.hist(data['Change'], bins=50)
plt.title("Distribution of changes")
plt.show()
#normal distribution shape

plt.plot(data["Date"], data["Volatility"])
plt.title("Volatility (10-day)")
plt.show()

sns.heatmap(data[['Open', 'High', 'Low', 'Close', 'Volume', 'Change']].corr(), annot=True)
plt.show()
#OHLC are (as expected) in perfect positive correlation

data["Change_lag1"] = data["Change"].shift(1)
data["Change_lag2"] = data["Change"].shift(2)

data["MA_diff"] = data["AVG_5"] - data["AVG_10"]
data["Vol_shift"] = data["Volatility"].shift(1)

data = data.replace([np.inf, -np.inf], np.nan)

features = [
    "Change",
    "AVG_5",
    "AVG_10",
    "Volatility",
    "Change_lag1",
    "Change_lag2",
    "MA_diff",
    "Vol_shift"
]

# drop NaNs created by rolling/lag features
data = data.dropna()

X = data[features]
y = data["target"]


split = int(len(data) * 0.8)

X_train = X[:split]
X_test = X[split:]
y_train = y[:split]
y_test = y[split:]


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("=== Logistic Regression ===")
print("Accuracy:", acc)
print("ROC-AUC:", roc_auc)


model2 = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    eval_metric="logloss"
)

model2.fit(X_train, y_train)

y_pred2 = model2.predict(X_test)
y_prob2 = model2.predict_proba(X_test)[:, 1]

acc2 = accuracy_score(y_test, y_pred2)
roc_auc2 = roc_auc_score(y_test, y_prob2)

print("\n=== XGBoost ===")
print("Accuracy:", acc2)
print("ROC-AUC:", roc_auc2)

coef = pd.DataFrame({
    "feature": features,
    "weight": model.coef_[0]
}).sort_values(by="weight", ascending=False)

print(coef)

baseline = max(y_test.mean(), 1 - y_test.mean())
print("Baseline accuracy:", baseline)