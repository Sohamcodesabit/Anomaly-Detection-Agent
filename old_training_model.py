import pandas as pd
import os
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Config
USE_SAMPLE = True

# Set paths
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

# Drop unused columns if needed
df_train = train_df.copy()
df_test = test_df.copy()
drop_cols = ['attack_cat']
df_train.drop(columns=drop_cols, inplace=True, errors='ignore')
df_test.drop(columns=drop_cols, inplace=True, errors='ignore')

# Identify columns
categorical_cols = ['proto', 'service', 'state']
numerical_cols = [col for col in df_train.columns if col not in categorical_cols + ['label']]

# Encode categorical
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    combined = pd.concat([df_train[col], df_test[col]], axis=0)
    le.fit(combined)
    df_train[col] = le.transform(df_train[col])
    df_test[col] = le.transform(df_test[col])
    encoders[col] = le

# Scale numerical
scaler = StandardScaler()
df_train[numerical_cols] = scaler.fit_transform(df_train[numerical_cols])
df_test[numerical_cols] = scaler.transform(df_test[numerical_cols])

# Final matrices
X_train = df_train.drop(columns=['label'])
y_train = df_train['label']
X_test = df_test.drop(columns=['label'])
y_test = df_test['label']

print("Preprocessing complete.")
print("X_train shape:", X_train.shape)
print("y_train distribution:\n", y_train.value_counts())

# Ask user for learning method
method = input("\nChoose learning method - 'unsupervised' (Isolation Forest) or 'supervised' (Random Forest): ").strip().lower()

if method == "unsupervised":
    print("\nTraining Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples='auto',
        contamination=0.3,
        max_features=1.0,
        random_state=42
    )
    iso_forest.fit(X_train)
    y_pred_test = iso_forest.predict(X_test)
    y_pred_test = [1 if x == -1 else 0 for x in y_pred_test]

elif method == "supervised":
    print("\nTraining Random Forest Classifier...")
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    rf_clf.fit(X_train, y_train)
    y_pred_test = rf_clf.predict(X_test)

else:
    raise ValueError("Invalid method. Please enter 'unsupervised' or 'supervised'.")

# Evaluation
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_test))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_test, target_names=["Normal", "Anomaly"]))
