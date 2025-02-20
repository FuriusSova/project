import pandas as pd
import language_tool_python

# Load LanguageTool for automatic corrections
tool = language_tool_python.LanguageTool('en-US')

def correct_text(text):
    """Apply automatic corrections using LanguageTool."""
    matches = tool.check(text)
    corrected_text = language_tool_python.utils.correct(text, matches)
    return corrected_text

# Load dataset (assuming a CSV file with 'text' and 'label' columns)
input_csv = "/home/userfs/d/ds1855/Desktop/project/BERT/processed_cefr_dataset.csv"  # Change this to your dataset file
output_csv = "/home/userfs/d/ds1855/Desktop/project/BERT/cefr_padded_dataset.csv"

# Load dataset
df = pd.read_csv(input_csv)
df = df.dropna()

# Generate corrected texts
df['corrected_text'] = df['text'].apply(correct_text)

# Concatenate original and corrected texts with a separator
df['padded_text'] = df['text'] + " [SEP] " + df['corrected_text']

# Save to a new CSV file
df.to_csv(output_csv, index=False)

print(f"New dataset saved to {output_csv}")
