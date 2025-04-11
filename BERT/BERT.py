import pandas as pd
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_curve, roc_auc_score, classification_report, ConfusionMatrixDisplay
import numpy as np
import matplotlib.pyplot as plt

# Define a custom dataset class
class CEFRDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=400):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        input_text = self.texts[idx]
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
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f"{device.type} device is in use")

# Load dataset (assuming a CSV file with 'text' and 'label' columns)
data_path = "/home/userfs/d/ds1855/Desktop/project/Dataset/truncated_cefr_dataset.csv" 

# Load dataset
df = pd.read_csv(data_path)
df = df.dropna()

# Convert CEFR levels to numeric labels
label_map = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3, 'C1': 4, 'C2': 5}
df['label'] = df['label'].map(label_map)

# Initialize BERT tokenizer
tokenizer = BertTokenizer.from_pretrained('/home/userfs/d/ds1855/Desktop/project/BERT/bert-base-uncased')

# Create dataset and dataloader
dataset = CEFRDataset(df['text'].tolist(), df['label'].tolist(), tokenizer)

# Split dataset into train, validation, and test sets
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])

# Load pre-trained BERT model for classification
model = BertForSequenceClassification.from_pretrained('/home/userfs/d/ds1855/Desktop/project/BERT/bert-base-uncased', num_labels=6)
model.to(device)  # Move the model to the appropriate device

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
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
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
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics  # Compute accuracy during evaluation
)

# Define function to compute evaluation metrics
def compute_test_metrics(model, test_dataset, batch_size=16):
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    all_labels = []
    all_predictions = []
    all_logits = []
    
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            predictions = torch.argmax(logits, dim=-1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_logits = np.array(all_logits)
    
    acc = accuracy_score(all_labels, all_predictions)
    cm = confusion_matrix(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_predictions, average='weighted')
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    
    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(model.config.num_labels):
        fpr[i], tpr[i], _ = roc_curve(all_labels == i, all_logits[:, i])
        roc_auc[i] = roc_auc_score(all_labels == i, all_logits[:, i])
    
    # Plot ROC curve for each class
    plt.figure()
    for i in range(model.config.num_labels):
        fpr_interp = np.linspace(0, 1, 100)
        tpr_interp = np.interp(fpr_interp, fpr[i], tpr[i])
        plt.plot(fpr_interp, tpr_interp, lw=2, label=f'ROC curve of class {i} (area = {roc_auc[i]:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig("/home/userfs/d/ds1855/Desktop/project/BERT/roc_curve.png")
    plt.close()
    
    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "all_labels": all_labels,
        "all_predictions": all_predictions
    }

# Train the model
# train_result = trainer.train()
# print(train_result)

# # Save the trained model
# print("Saving the model")
# model.save_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
# tokenizer.save_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
# Evaluate the model on the test dataset

# Load the pre-trained model and tokenizer
pretrained_model = BertForSequenceClassification.from_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
tokenizer = BertTokenizer.from_pretrained("/home/userfs/d/ds1855/Desktop/project/BERT/cefr_bert_model")
pretrained_model.to(device)  # Move the model to the appropriate device

test_metrics = compute_test_metrics(pretrained_model, test_dataset)
print(test_metrics)

# Print classification report
print("\nClassification Report:")
print(classification_report(test_metrics['all_labels'], test_metrics['all_predictions'], target_names=label_map.keys(), zero_division=0))

# Display confusion matrix with class names
disp = ConfusionMatrixDisplay(confusion_matrix=test_metrics['confusion_matrix'], display_labels=label_map.keys())
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.savefig("/home/userfs/d/ds1855/Desktop/project/BERT/confusion_matrix.png")
plt.close()