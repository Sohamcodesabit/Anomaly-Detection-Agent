import pandas as pd
import os
import logging
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# --------------------- Logging Setup ---------------------
os.makedirs("logs", exist_ok=True)
log_filename = datetime.now().strftime("logs/rf_tuning_%Y-%m-%d_%H-%M-%S.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)

# --------------------- Config ---------------------
USE_SAMPLE = False

if USE_SAMPLE:
    train_path = "sample_data/train_sample.csv"
    test_path = "sample_data/test_sample.csv"
else:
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

# --------------------- Hyperparameter Tuning ---------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': ['balanced']
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='f1_weighted', verbose=2, n_jobs=-1)

logging.info("Starting hyperparameter tuning for Random Forest...")
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
logging.info("Best Parameters Found: %s", grid_search.best_params_)

# Save best parameters to file
os.makedirs("tuned_models", exist_ok=True)
with open("tuned_models/rf_best_params.txt", "w") as f:
    f.write(str(grid_search.best_params_))

logging.info("Best Random Forest model saved.")
