import pandas as pd
import re
import unicodedata

def clean_text(text):
    """
    Cleans unreadable symbols and normalizes text encoding.
    """
    if not isinstance(text, str):  
        return text  # Skip if not a string

    # Try fixing encoding issues safely
    try:
        text = text.encode('latin-1', errors='ignore').decode('utf-8', errors='ignore')  
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass  # If there's still an issue, ignore it safely

    # Normalize Unicode characters (e.g., fancy quotes → normal quotes)
    text = unicodedata.normalize("NFKC", text)

    # Remove non-printable and weird symbols
    text = re.sub(r'[^\x20-\x7E]', '', text)  # Keeps only standard ASCII characters

    return text.strip()  # Remove extra spaces

# Load the dataset with explicit encoding
try:
    df = pd.read_csv("/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv", encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv("/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv", encoding="ISO-8859-1")

# Apply the cleaning function
df["text"] = df["text"].astype(str).apply(clean_text)

# Save the cleaned dataset
df.to_csv("/home/userfs/d/ds1855/Desktop/project/Dataset/cleaned_cefr_dataset.csv", index=False, encoding="utf-8")

print("Cleaning complete. Saved as cleaned_cefr_dataset.csv")