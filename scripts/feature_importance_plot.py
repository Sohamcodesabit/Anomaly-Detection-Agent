# scripts/feature_importance_plot.py
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure plots directory exists
os.makedirs("plots", exist_ok=True)

# Load the tuned Random Forest model
model_path = "tuned_models/rf_best_params.joblib"
rf_model = joblib.load(model_path)

# Load a sample of the training dataset for feature names
sample_df = pd.read_csv("data/UNSW_NB15_training-set.csv")

# Drop unused or target columns
categorical_cols = ['proto', 'service', 'state']
drop_cols = ['attack_cat']
sample_df.drop(columns=drop_cols, inplace=True, errors='ignore')
sample_df.drop(columns=['label'], inplace=True)

feature_names = sample_df.columns.tolist()
importances = rf_model.feature_importances_

# Create a DataFrame for plotting
feat_imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Plot
plt.figure(figsize=(12, 8))
sns.barplot(data=feat_imp_df.head(20), x='Importance', y='Feature', palette="viridis")
plt.title("Top 20 Feature Importances - Random Forest")
plt.tight_layout()

# Save plot
plot_path = "plots/feature_importance_rf.png"
plt.savefig(plot_path)
print(f"Feature importance plot saved to: {plot_path}")
