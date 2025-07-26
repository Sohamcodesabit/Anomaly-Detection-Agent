import pandas as pd
import os
import logging
from datetime import datetime
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from visualization_utils import plot_confusion_matrix, plot_roc_curve
import glob
import ast
from joblib import dump
# --------------------- Logging Setup ---------------------
os.makedirs("logs", exist_ok=True)
log_filename = datetime.now().strftime("logs/app_%Y-%m-%d_%H-%M-%S.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)

# --------------------- Report Saving ---------------------
def save_evaluation_report(method_name, y_true, y_pred):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"reports/{method_name}_report_{timestamp}.txt"
    os.makedirs("reports", exist_ok=True)

    report = classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"])
    matrix = confusion_matrix(y_true, y_pred)

    with open(filename, 'w') as f:
        f.write(f"{method_name} Evaluation Report ({timestamp})\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(matrix) + "\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    logging.info(f"Evaluation report saved to {filename}")

# --------------------- Save Best Parameters ---------------------
def save_best_parameters(model_name, params):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"tuned_models/{model_name}_params_{timestamp}.txt"
    os.makedirs("tuned_models", exist_ok=True)
    with open(filename, 'w') as f:
        f.write(f"Best parameters for {model_name} ({timestamp}):\n")
        for key, value in params.items():
            f.write(f"{key}: {value}\n")
    logging.info(f"Saved best parameters to {filename}")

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

logging.info(f"Loaded {'sample' if USE_SAMPLE else 'full'} dataset.")
logging.info(f"Train shape: {train_df.shape}")
logging.info(f"Test shape: {test_df.shape}")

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
X_test = df_test.drop(columns=['label'])
y_test = df_test['label']

logging.info("Preprocessing complete.")
logging.info(f"X_train shape: {X_train.shape}")
logging.info("y_train distribution:\n%s", y_train.value_counts())

# --------------------- Model Training ---------------------
method = input("Choose learning method - 'unsupervised' (Isolation Forest) or 'supervised' (Random Forest): ").strip().lower()

if method == "unsupervised":
    contamination_ratio = min(y_train.sum() / len(y_train), 0.5)
    logging.info(f"Using contamination ratio: {contamination_ratio:.4f}")

    logging.info("Training Isolation Forest with tuned parameters...")
    iso_forest = IsolationForest(
        n_estimators=300,
        max_samples='auto',
        contamination=contamination_ratio,
        max_features=0.7,
        random_state=42,
        n_jobs=-1
    )
    iso_forest.fit(X_train)
    y_pred_test = iso_forest.predict(X_test)
    y_pred_test = [1 if x == -1 else 0 for x in y_pred_test]

    save_evaluation_report("IsolationForest_Tuned", y_test, y_pred_test)
    save_best_parameters("IsolationForest_Tuned", iso_forest.get_params())
    plot_confusion_matrix(y_test, y_pred_test, method_name="IsolationForest")

elif method == "supervised":
    logging.info("Training Random Forest Classifier with class_weight='balanced'...")
    rf_clf = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced',
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=1
    )
    rf_clf.fit(X_train, y_train)
    os.makedirs("models/tuned_models", exist_ok=True)
    model_save_path = "models/tuned_models/random_forest_tuned.joblib"
    dump(rf_clf, model_save_path)
    logging.info(f"Tuned Random Forest model saved to {model_save_path}")

    y_pred_test = rf_clf.predict(X_test)

    save_evaluation_report("RandomForest_Balanced", y_test, y_pred_test)
    save_best_parameters("RandomForest_Balanced", rf_clf.get_params())
    plot_confusion_matrix(y_test, y_pred_test, method_name="RandomForest")
    plot_roc_curve(rf_clf, X_test, y_test, method_name="RandomForest")

else:
    raise ValueError("Invalid method. Please enter 'unsupervised' or 'supervised'.")

logging.info("Confusion Matrix:\n%s", confusion_matrix(y_test, y_pred_test))
logging.info("Classification Report:\n%s", classification_report(y_test, y_pred_test, target_names=["Normal", "Anomaly"]))
