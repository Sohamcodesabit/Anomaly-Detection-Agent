import pandas as pd
import os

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
