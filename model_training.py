import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error, mean_squared_error
import joblib

FEATURES = [
    'search_interest_ma_4w','search_interest_ma_12w','search_interest_std_12w',
    'search_interest_lag_1w','search_interest_lag_2w','search_interest_lag_4w',
    'seasonal_factor','covid_impact','trend_factor',
    'gdp_urb_interaction','forest_pop_interaction',
    'month_sin','month_cos','week_sin','week_cos',
    'region_mean_interest','category_mean_interest'
]

def load_ml_data(filename='iit_dataset_enhanced.xlsx'):
    df = pd.read_excel(filename)
    df['date'] = pd.to_datetime(df['date'])
    return df

def split_data(df):
    train = df[df['date']<'2024-01-01']
    test  = df[df['date']>='2024-01-01']
    X_train = train[FEATURES]
    y_train = train['is_spike']
    X_test  = test[FEATURES]
    y_test  = test['is_spike']
    return X_train, X_test, y_train, y_test

def train_classifiers(X_train, y_train, X_test, y_test):
    models = {
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }
    for name, m in models.items():
        m.fit(X_train, y_train)
        preds = m.predict(X_test)
        print(f"\n{name} Classification Report:")
        print(classification_report(y_test, preds, digits=3))
        print(f"{name} Confusion Matrix:\n", confusion_matrix(y_test, preds))
        joblib.dump(m, f'{name.lower()}_spike_model.pkl')
    return models

def train_regressor(df):
    reg_df = df[df['spike_magnitude']>0]
    train = reg_df[reg_df['date']<'2024-01-01']
    test  = reg_df[reg_df['date']>='2024-01-01']
    X_tr = train[FEATURES]; y_tr = train['spike_magnitude']
    X_te = test[FEATURES];  y_te = test['spike_magnitude']
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_tr, y_tr)
    pred = reg.predict(X_te)
    mae = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    print("\nRegression Metrics:")
    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    joblib.dump(reg, 'rf_spike_regressor.pkl')
    return reg

if __name__ == '__main__':
    df = load_ml_data()
    X_train, X_test, y_train, y_test = split_data(df)
    train_classifiers(X_train, y_train, X_test, y_test)
    train_regressor(df)
    print("Models saved.")
