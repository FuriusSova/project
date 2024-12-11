from transformers import BertTokenizer, BertForSequenceClassification
import torch
from torch.utils.data import DataLoader
from transformers import AdamW

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased')

text = "Hello, BERT is great for NLP tasks!"

# Tokenize the input text
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

# Print tokenized output
print(inputs)

with torch.no_grad():  # Disables gradient computation for inference
    outputs = model(**inputs)

# Extract logits (raw predictions) from the output
logits = outputs.logits

# Print logits
print(logits)

predicted_class = torch.argmax(logits, dim=1)

# Print the predicted class
print(predicted_class.item())