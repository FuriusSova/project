import numpy as np
import pandas as pd

# Load the dataset
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/cefr_leveled_texts.csv')
df = df.dropna()

# Calculate the number of samples for each class
class_counts = df['label'].value_counts()

# Print the number of samples for each class
print("Number of samples for each class:")
print(class_counts)

# Calculate the lengths of the texts
df['text_length'] = df['text'].apply(len)

# Group by class and calculate max, min, and average length of texts for each class
length_stats = df.groupby('label')['text_length'].agg(['max', 'min', 'mean'])

# Print the length statistics for each class
print("\nLength statistics for each class:")
print(length_stats)

lengths = [len(sentence.split()) for sentence in df['text']]
print(np.percentile(lengths, 95))