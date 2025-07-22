import pandas as pd

# Load full datasets (adjust paths as needed)
train_full = pd.read_csv("data/UNSW_NB15_training-set.csv")
test_full = pd.read_csv("data/UNSW_NB15_testing-set.csv")

# Sample 1000 rows (or fewer if needed)
train_sample = train_full.sample(n=1000, random_state=42)
test_sample = test_full.sample(n=500, random_state=42)

# Save the samples
train_sample.to_csv("sample_data/train_sample.csv", index=False)
test_sample.to_csv("sample_data/test_sample.csv", index=False)

print("Sample datasets created successfully.")
