import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from gensim.models import KeyedVectors
from sklearn.preprocessing import LabelEncoder

# Custom dataset class
class SpeechDataset(Dataset):
    def __init__(self, text, labels, word2vec_model, max_len=161):
        self.text = text
        self.labels = labels
        self.word2vec = word2vec_model
        self.max_len = max_len

    def __len__(self):
        return len(self.text)

    def embed_sentence(self, sentence):
        words = sentence.split()
        embeddings = [self.word2vec[word] if word in self.word2vec else np.zeros(300) for word in words]
        if len(embeddings) < self.max_len:
            embeddings += [np.zeros(300)] * (self.max_len - len(embeddings))
        else:
            embeddings = embeddings[:self.max_len]
        return np.array(embeddings)

    def __getitem__(self, idx):
        prompt_emb = self.embed_sentence(self.text[idx])
        return torch.tensor(prompt_emb, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)

# LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, embedding_dim=300, hidden_dims=[75, 25, 25, 20, 6], output_dim=6, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm_layers = nn.ModuleList()
        input_dim = embedding_dim
        for hidden_dim in hidden_dims:
            self.lstm_layers.append(nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True, dropout=0.0))
            input_dim = hidden_dim
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_dims[-1], output_dim)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
            x = self.dropout(x)
        last_out = x[:, -1, :]
        out = self.fc(last_out)
        return self.softmax(out)

# Training Function
def train_model(model, train_loader, val_loader, optimizer, criterion, num_epochs=50):
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        correct, total = 0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            optimizer.step()
            
            train_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
        
        train_acc = correct / total
        val_loss, val_acc = evaluate_model(model, val_loader, criterion)
        # scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # torch.save(model.state_dict(), "best_model.pth")
            # print("Model saved!")

# Evaluation Function
def evaluate_model(model, val_loader, criterion):
    model.eval()
    val_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    return val_loss / len(val_loader), correct / total

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"{device.type} device is in use")

# Example usage (assuming data is available)
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/LSTM/cefr_leveled_texts.csv')
text = df["text"].tolist()
labels = df["label"].tolist()
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)
word2vec_model = KeyedVectors.load_word2vec_format('/home/userfs/d/ds1855/Desktop/project/Word2Vec/GoogleNews-vectors-negative300.bin.gz', binary=True)
dataset = SpeechDataset(text, labels, word2vec_model)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(dataset, batch_size=32, shuffle=False)

model = LSTMModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
train_model(model, train_loader, val_loader, optimizer, criterion)
