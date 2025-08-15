import pandas as pd
import glob
import os
from sklearn.model_selection import train_test_split

# Path to your parquet files (adjust as needed)
parquet_dir = './cleanedData/'  # e.g., './data/'
parquet_files = glob.glob(os.path.join(parquet_dir, '*.parquet'))

# 1. Combine all Parquet files into one DataFrame
all_data = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
all_data.loc[all_data["label"].isna(), "label"] = all_data["category"]
all_data = all_data.drop(columns=["category"])
# Optional: Shuffle data before splitting
all_data = all_data.sample(frac=1, random_state=42).reset_index(drop=True)
all_data = all_data[all_data["label"].notna() & (all_data["label"] != None)]
labels = all_data["label"]

# 2. Split into train (70%), val (20%), test (10%)
train_data, temp_data = train_test_split(all_data, test_size=0.3, random_state=42, stratify=labels)
val_labels = temp_data["label"]
val_data, test_data = train_test_split(temp_data, test_size=1/3, random_state=42, stratify=val_labels)  # 1/3 of 30% = 10%

# 3. Save to separate Parquet files
train_data.to_parquet('train.parquet', index=False)
val_data.to_parquet('val.parquet', index=False)
test_data.to_parquet('test.parquet', index=False)

print("Done! Files saved as: train.parquet, val.parquet, test.parquet")