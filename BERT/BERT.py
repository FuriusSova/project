import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score

# Define a custom dataset class
class CEFRDataset(Dataset):
    def __init__(self, padded_texts, labels, tokenizer, max_length=400):
        self.padded_texts = padded_texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.padded_texts)

    def __getitem__(self, idx):
        input_text = self.padded_texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            input_text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
            stride=128  # Creates overlapping chunks
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze().to(device),
            'attention_mask': encoding['attention_mask'].squeeze().to(device),
            'labels': torch.tensor(label, dtype=torch.long).to(device)
        }

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"{device.type} device is in use")

# Load dataset (assuming a CSV file with 'text' and 'label' columns)
data_path = "/home/userfs/d/ds1855/Desktop/project/BERT/cefr_padded_dataset.csv" 

# Load dataset
df = pd.read_csv(data_path)
df = df.dropna()

# Convert CEFR levels to numeric labels
label_map = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3, 'C1': 4, 'C2': 5}
df['label'] = df['label'].map(label_map)

# Initialize BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create dataset and dataloader
dataset = CEFRDataset(df['padded_text'].tolist(), df['label'].tolist(), tokenizer)

# Split dataset into train and validation sets
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, eval_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# Load pre-trained BERT model for classification
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=6)

# Define function to compute accuracy
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = torch.argmax(torch.tensor(logits), dim=-1).cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    acc = accuracy_score(labels, predictions)
    return {"accuracy": acc}

# Define training arguments
training_args = TrainingArguments(
    output_dir="/home/userfs/d/ds1855/Desktop/project/BERT/results",
    eval_strategy='epoch',
    save_strategy='no',
    num_train_epochs=10,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    warmup_steps=500,
    weight_decay=0.01,
    logging_steps=100,
    learning_rate=0.0001,
    report_to='none'
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics  # Compute accuracy during evaluation
)

# Train the model
train_result = trainer.train()
print(train_result)

# Save the trained model
print("Saving the model")
model.save_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
tokenizer.save_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
