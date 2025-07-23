import pandas as pd
import os
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Config flags
USE_SAMPLE = True
USE_SUPERVISED = False  # Set True to use Random Forest, False for Isolation Forest

# Set paths based on the config
if USE_SAMPLE:
    train_path = "sample_data/train_sample.csv"
    test_path = "sample_data/test_sample.csv"
else:
    train_path = "data/UNSW_NB15_training-set.csv"
    test_path = "data/UNSW_NB15_testing-set.csv"

# Load datasets
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Loaded {'sample' if USE_SAMPLE else 'full'} dataset.")
print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

# Preprocessing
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
X_test = df_test.drop(columns=['label'])
y_test = df_test['label']

print("Preprocessing complete.")
print("X_train shape:", X_train.shape)
print("y_train distribution:\n", y_train.value_counts())

# ---------- Isolation Forest ----------
def run_isolation_forest():
    print("\n Training Isolation Forest...")
    model = IsolationForest(
        n_estimators=200,
        max_samples='auto',
        contamination=0.3,
        max_features=1.0,
        random_state=42
    )
    model.fit(X_train)
    y_pred = model.predict(X_test)
    y_pred = [1 if x == -1 else 0 for x in y_pred]  # Convert to anomaly/normal

    print("\n Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

# ---------- Random Forest ----------
def run_random_forest():
    print("\n Training Random Forest Classifier...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\n Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

# ---------- Run ----------
if USE_SUPERVISED:
    run_random_forest()
else:
    run_isolation_forest()
