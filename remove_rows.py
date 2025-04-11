import pandas as pd

# Load the CSV file
file_path = '/home/userfs/d/ds1855/Desktop/project/Dataset/truncated_cefr_dataset.csv'
df = pd.read_csv(file_path)

# Filter rows where the length of the text in the "padded_text" column is >= 400
df = df[df['text'].str.len() >= 250]

# Save the filtered DataFrame back to the CSV file
df.to_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/reduced_cefr_dataset.csv', index=False)

print("Rows with padded_text length less than 400 have been removed.")