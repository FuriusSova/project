import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize

# Ensure nltk resources are available
nltk.download('punkt')

def split_text(text, max_length=809):
    """
    Splits a long text into meaningful parts, ensuring each part is no longer than max_length.
    """
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_length:
            current_chunk += " " + sentence if current_chunk else sentence
        else:
            chunks.append(current_chunk)
            current_chunk = sentence
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

# Load dataset (modify filepath as needed)
df = pd.read_csv("/home/userfs/d/ds1855/Desktop/project/Dataset/cefr_leveled_texts.csv")

# Process texts
new_data = []
for _, row in df.iterrows():
    text, label = row['text'], row['label']
    if len(text) > 250:
        split_texts = split_text(text)
        for part in split_texts:
            new_data.append({'text': part, 'label': label})
    else:
        new_data.append({'text': text, 'label': label})

# Create new DataFrame
new_df = pd.DataFrame(new_data)

# Specify the minimum length
min_length = 300

# Filter out records with text length less than the specified minimum length
filtered_df = new_df[new_df['text'].apply(len) >= min_length]

# Save the filtered dataset
filtered_df.to_csv("/home/userfs/d/ds1855/Desktop/project/Dataset/processed_lstm_cefr_dataset.csv", index=False)

