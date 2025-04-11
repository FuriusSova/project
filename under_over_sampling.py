from sklearn.utils import resample
import pandas as pd

# Load the dataset
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/cefr_padded_bert_dataset.csv')
df = df.dropna()

# Define the target number of samples for each class (e.g., the average class size)
target_samples = int(df['label'].value_counts().mean())

# Create a balanced dataset
balanced_df = pd.DataFrame()
for label in df['label'].unique():
    class_subset = df[df['label'] == label]
    if len(class_subset) < target_samples:
        # Oversample minority classes
        resampled_subset = resample(class_subset, 
                                    replace=True, 
                                    n_samples=target_samples, 
                                    random_state=42)
    else:
        # Undersample majority classes
        resampled_subset = resample(class_subset, 
                                    replace=False, 
                                    n_samples=target_samples, 
                                    random_state=42)
    balanced_df = pd.concat([balanced_df, resampled_subset])

# Shuffle the balanced dataset
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

balanced_df.to_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv', index=False)

# Print the new class distribution
print("Balanced class distribution:")
print(balanced_df['label'].value_counts())