from sklearn.utils import resample
import pandas as pd

# Load the dataset
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/reduced_cefr_dataset.csv')
df = df.dropna()

# Find the minimum number of samples in any class
min_samples = df['label'].value_counts().min()

# Create a balanced dataset by undersampling
balanced_df = pd.DataFrame()
for label in df['label'].unique():
    class_subset = df[df['label'] == label]
    undersampled_subset = resample(class_subset, 
                                    replace=False,  # No replacement
                                    n_samples=min_samples,  # Match the minority class
                                    random_state=42)
    balanced_df = pd.concat([balanced_df, undersampled_subset])

# Shuffle the balanced dataset
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

balanced_df.to_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv', index=False)

# Print the new class distribution
print("Balanced class distribution:")
print(balanced_df['label'].value_counts())