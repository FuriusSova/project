import numpy as np
import pandas as pd

# Load the dataset
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv')
df = df.dropna()

text = "padded_text"

# Calculate the number of samples for each class
class_counts = df['label'].value_counts()

# Print the number of samples for each class
print("Number of samples for each class:")
print(class_counts)

# Calculate the lengths of the texts
df['text_length'] = df[text].apply(len)

# Group by class and calculate max, min, and average length of texts for each class
length_stats = df.groupby('label')['text_length'].agg(['max', 'min', 'mean'])

# Print the length statistics for each class
print("\nLength statistics for each class:")
print(length_stats)

lengths = df[text].str.len()
print("95 percentile: " + str(np.percentile(lengths, 95)))

# Print the percentage of each class
print("\nPercentage of each class:")
print(class_counts / len(df))

# Weighted average of text max lengths
class_weights = {}
total_weight = 0
for label, count in class_counts.items():
    class_weights[label] = 1 / count
    total_weight += class_weights[label]
normalized_weights = {label: weight / total_weight for label, weight in class_weights.items()}

max_length_avarage = 0
for label, count in class_counts.items():
    max_length_avarage += length_stats.loc[label]['max'] * normalized_weights[label]
print("Weighted average of text max lengths: " + str(max_length_avarage))