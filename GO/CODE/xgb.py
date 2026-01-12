import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
import dataload
from sklearn.model_selection import train_test_split



# 设置 numpy 在遇到浮点数溢出时不发出警告
np.seterr(over='ignore')
plt.rcParams["font.family"] = ["Times New Roman", "serif"]
# 定义平均模型
class AverageModel:
    def __init__(self, models):
        self.models = models

    def fit(self, X, y):
        for model in self.models:
            model.fit(X, y)

    def predict(self, X):
        predictions = [model.predict(X) for model in self.models]
        return np.mean(predictions, axis=0)


file_path = '../data/T4.xlsx'
df = pd.read_excel(file_path)


l_all = len(df)

X, Y = dataload.dataload(df, l_all)

# 定义超参数网格
param_grids = {
    'xgb': {
        'n_estimators': [50],
        'learning_rate': [0.1],
        'max_depth': [9],
        'subsample': [0.5],
        'colsample_bytree': [0.8],
        'lambda': [0.01, 0.1, 1, 10],
        'alpha': [0.01, 0.1, 1]
    },
}


all_results = {}


X_train, X_test, Y_train, Y1_test = train_test_split(X, Y, test_size=0.2, random_state=42)


scaler_X = MinMaxScaler()
scaler_X.fit_transform(X)
X_train_scaled = scaler_X.transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

from xgboost import XGBRegressor
model = XGBRegressor(random_state=42)
rfe = RFE(model, n_features_to_select=20)
X_train_rfe = rfe.fit_transform(X_train_scaled, Y_train)
X_test_rfe = rfe.transform(X_test_scaled)


models = {
    'xgb': xgb.XGBRegressor(random_state=42)
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
current_results = {}

results = []
for name, model in models.items():
    grid_search = GridSearchCV(estimator=model, param_grid=param_grids[name], cv=kf, scoring='r2', n_jobs=1)
    grid_search.fit(X_train_rfe, Y_train)
    best_model = grid_search.best_estimator_
    print(f" {name}: {grid_search.best_params_}")
    y_pred_train = best_model.predict(X_train_rfe)
    y_pred_test = best_model.predict(X_test_rfe)
    r2_train = r2_score(Y_train, y_pred_train)
    r2_test = r2_score(Y1_test, y_pred_test)
    mae_test = mean_absolute_error(Y1_test, y_pred_test)
    mae_train = mean_absolute_error(Y_train, y_pred_train)
    # 计算RMSE
    rmse_train = np.sqrt(mean_squared_error(Y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(Y1_test, y_pred_test))
    print(f" {name} - Train R²: {r2_train:.4f}, Test R²: {r2_test:.4f}, Test MAE: {mae_test:.4f}, Test RMSE: {rmse_test:.4f}")
    results.append({
        'model_combination': ('XGBoost',),
        'r2_train': r2_train,
        'r2_test': r2_test,
        'mae_test': mae_test,
        'mae_train': mae_train,
        'rmse_train': rmse_train,
        'rmse_test': rmse_test,
        'y_pred_test': y_pred_test,
        'y_pred_train': y_pred_train
    })


results_df = pd.DataFrame(results)



def plot_top_models(models_df, title):
    for idx, result in models_df.iterrows():
        plt.figure(figsize=(11, 9))

        plt.scatter(Y1_test, result['y_pred_test'], s=200, alpha=0.7, color='dodgerblue', marker='P', label="Test Set")

        plt.scatter(Y_train, result['y_pred_train'], s=200, alpha=0.7, color='orchid', marker='D', label="Train Set")

        plt.plot([min(min(Y1_test), min(Y_train)), max(max(Y1_test), max(Y_train))],
                 [min(min(Y1_test), min(Y_train)), max(max(Y1_test), max(Y_train))],
                 'r--', lw=2, label="Perfect Fit")

        plt.xlabel('Actual Value', fontsize=40)
        plt.ylabel('Predicted Value', fontsize=40)


        plt.legend(fontsize=40, loc='upper left', bbox_to_anchor=(0, 1), frameon=False)

        plt.xticks(fontsize=30)
        plt.yticks(fontsize=30)

        plt.grid(False)

        plt.show()

plot_top_models(results_df, "model")
