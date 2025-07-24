import pandas as pd
import os
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from datetime import datetime
import json

# --------------------- Config ---------------------
train_path = "data/UNSW_NB15_training-set.csv"
test_path = "data/UNSW_NB15_testing-set.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# --------------------- Preprocessing ---------------------
df_train = train_df.copy()
df_test = test_df.copy()
drop_cols = ['attack_cat']
df_train.drop(columns=drop_cols, inplace=True, errors='ignore')
df_test.drop(columns=drop_cols, inplace=True, errors='ignore')

categorical_cols = ['proto', 'service', 'state']
numerical_cols = [col for col in df_train.columns if col not in categorical_cols + ['label']]

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([df_train[col], df_test[col]], axis=0)
    le.fit(combined)
    df_train[col] = le.transform(df_train[col])
    df_test[col] = le.transform(df_test[col])
    encoders[col] = le

scaler = StandardScaler()
df_train[numerical_cols] = scaler.fit_transform(df_train[numerical_cols])
df_test[numerical_cols] = scaler.transform(df_test[numerical_cols])

X_train = df_train.drop(columns=['label'])
y_train = df_train['label']

# --------------------- Isolation Forest Tuning ---------------------
contamination_ratio = min(y_train.sum() / len(y_train), 0.5)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_samples': ['auto', 0.7, 0.9],
    'max_features': [0.5, 0.7, 1.0]
}

iso_forest = IsolationForest(
    contamination=contamination_ratio,
    random_state=42,
    n_jobs=-1
)

grid_search = GridSearchCV(iso_forest, param_grid, cv=3, scoring='accuracy', verbose=2, n_jobs=-1)
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_

# --------------------- Save Best Params ---------------------
os.makedirs("tuned_models", exist_ok=True)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
param_path = f"tuned_models/isolation_forest_best_params_{timestamp}.txt"

with open(param_path, 'w') as f:
    f.write("Best Isolation Forest Hyperparameters:\n")
    for k, v in best_params.items():
        f.write(f"{k}: {v}\n")

print(f"Best parameters saved to {param_path}")
