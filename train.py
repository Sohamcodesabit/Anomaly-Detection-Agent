import pandas as pd
import os
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix
# Config
USE_SAMPLE = True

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
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Drop unused columns if needed
df_train = train_df.copy()
df_test = test_df.copy()

# Remove columns not used for detection (optional)
drop_cols = ['attack_cat']  # 'id' column may also be present in some versions
df_train.drop(columns=drop_cols, inplace=True, errors='ignore')
df_test.drop(columns=drop_cols, inplace=True, errors='ignore')

# Identify categorical and numerical columns
categorical_cols = ['proto', 'service', 'state']
numerical_cols = [col for col in df_train.columns if col not in categorical_cols + ['label']]

# Encode categorical features
encoders = {}
# Encode categorical features (fit on combined data to avoid unseen labels)
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    
    # Combine train and test to fit
    combined = pd.concat([df_train[col], df_test[col]], axis=0)
    le.fit(combined)

    df_train[col] = le.transform(df_train[col])
    df_test[col] = le.transform(df_test[col])

    encoders[col] = le


# Scale numerical features
scaler = StandardScaler()
df_train[numerical_cols] = scaler.fit_transform(df_train[numerical_cols])
df_test[numerical_cols] = scaler.transform(df_test[numerical_cols])

# Final feature matrix (X) and target (y)
X_train = df_train.drop(columns=['label'])
y_train = df_train['label']

X_test = df_test.drop(columns=['label'])
y_test = df_test['label']

print("Preprocessing complete.")
print("X_train shape:", X_train.shape)
print("y_train distribution:\n", y_train.value_counts())

# Train the Isolation Forest model (unsupervised)
print("Training Isolation Forest...")
iso_forest = IsolationForest(
    n_estimators=200,
    max_samples='auto',
    contamination=0.3,  # Adjust based on expected anomaly rate
    max_features=1.0,
    random_state=42
)
iso_forest.fit(X_train)

# Predict anomaly scores on test data
y_pred_test = iso_forest.predict(X_test)

# Convert predictions: -1 → anomaly (1), 1 → normal (0)
y_pred_test = [1 if x == -1 else 0 for x in y_pred_test]

# Evaluation
print("\n Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_test))

print("\n Classification Report:")
print(classification_report(y_test, y_pred_test, target_names=["Normal", "Anomaly"]))


