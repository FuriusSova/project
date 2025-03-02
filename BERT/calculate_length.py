import pandas as pd


df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/BERT/cefr_padded_dataset.csv')
df = df.dropna()
prompts = df["padded_text"].tolist()

max_length = 0
min_length = 1000
total_lenght = 0
for text in prompts:
    if len(text) > max_length:
        max_length = len(text)
    if len(text) < min_length:
        min_length = len(text)
    total_lenght += len(text)
average_length = total_lenght / len(prompts)
print(max_length, min_length, average_length)