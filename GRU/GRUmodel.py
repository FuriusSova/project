import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from gensim.models import KeyedVectors
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau

max_length = 532

# Custom dataset class
class CefrDataset(Dataset):
    def __init__(self, text, labels, word2vec_model, max_len=max_length):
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
        length = min(len(self.text[idx].split()), self.max_len)
        return torch.tensor(prompt_emb, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long), length

class GRUModel(nn.Module):
    def __init__(self, input_dim=300, seq_len=max_length, 
                 hidden_dim1=64, hidden_dim2=32, output_dim=6, dropout_rate=0.2):
        super(GRUModel, self).__init__()

        self.gru1 = nn.GRU(input_size=input_dim, hidden_size=hidden_dim1, batch_first=True, bidirectional=False, dropout=0.0)
        self.gru2 = nn.GRU(input_size=hidden_dim1, hidden_size=hidden_dim2, batch_first=True, bidirectional=False, dropout=0.0)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(seq_len * hidden_dim2, 128)
        self.fc2 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, output_dim)

    def forward(self, x):
        x, _ = self.gru1(x)                 # [batch_size, seq_len, 64]
        x, _ = self.gru2(x)                 # [batch_size, seq_len, 32]
        x = self.flatten(x)                 # [batch_size, 32000]
        x = torch.relu(self.fc1(x))         # [batch_size, 128]
        x = torch.relu(self.fc2(x))         # [batch_size, 64]
        x = self.dropout(x)                 # [batch_size, 64]
        x = torch.relu(self.fc3(x))         # [batch_size, 32]
        x = self.fc4(x)                     # [batch_size, 9]
        return x

def get_weighted_loss(class_counts):
    total = sum(class_counts)
    weights = [total / (6 * c) for c in class_counts]
    return nn.CrossEntropyLoss(weight=torch.tensor(weights))

# Training Function
def train_model(model, train_loader, val_loader, optimizer, criterion, scheduler, num_epochs=100):
    best_val_loss = float('inf')
    train_losses = []  # To store training losses
    val_losses = []    # To store validation losses
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0
        correct, total = 0, 0
        
        for inputs, labels, lengths in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            lengths = lengths.cpu().int()  # Move lengths to CPU and convert to int
            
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
        train_loss /= len(train_loader)  # Average training loss
        train_losses.append(train_loss)  # Store training loss
        
        # Evaluate on validation set
        val_loss, val_acc = evaluate_model(model, val_loader, criterion)
        val_losses.append(val_loss)  # Store validation loss
        
        # Log the learning rate
        current_lr = scheduler.get_last_lr()[0]
        
        print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Learning Rate: {current_lr:.6f}")
        
        # Update the scheduler
        scheduler.step(val_loss)
        
        # Save the best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "/home/userfs/d/ds1855/Desktop/project/GRU/gru_trained.pth")
            print("Model saved!")
    
    # Plot the training and validation losses
    plot_losses(train_losses, val_losses)

# Function to plot losses
def plot_losses(train_losses, val_losses):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid()
    plt.savefig("/home/userfs/d/ds1855/Desktop/project/GRU/loss_plot.png")  # Save the plot
    plt.show()

# Evaluation Function
def evaluate_model(model, val_loader, criterion):
    model.eval()
    val_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for inputs, labels, lengths in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            lengths = lengths.cpu().int()  # Move lengths to CPU and convert to int
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    return val_loss / len(val_loader), correct / total

# Test Function
def test_model(model, test_loader, criterion, class_names):
    model.load_state_dict(torch.load("/home/userfs/d/ds1855/Desktop/project/GRU/gru_trained.pth"))
    model.eval()
    test_loss, correct, total = 0, 0, 0
    all_labels = []
    all_predictions = []
    all_probabilities = []
    
    with torch.no_grad():
        for inputs, labels, lengths in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            lengths = lengths.cpu().int()  # Move lengths to CPU and convert to int
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(outputs.cpu().numpy())
    
    test_loss /= len(test_loader)
    test_acc = correct / total
    
    # Calculate additional metrics
    cm = confusion_matrix(all_labels, all_predictions, labels=np.arange(len(class_names)))
    precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_predictions, average='weighted')
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    
    print(f"Confusion Matrix:\n{cm}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Print classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions, target_names=class_names, zero_division=0))

    # Display confusion matrix with class names
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.savefig("/home/userfs/d/ds1855/Desktop/project/GRU/confusion_matrix.png")
    plt.close()

    # ROC Curve and AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(model.fc4.out_features):
        fpr[i], tpr[i], _ = roc_curve(np.array(all_labels) == i, np.array(all_probabilities)[:, i])
        roc_auc[i] = roc_auc_score(np.array(all_labels) == i, np.array(all_probabilities)[:, i])
    
    # Plot ROC curve for each class
    plt.figure()
    for i in range(model.fc4.out_features):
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

    # Save the plot to a file
    plt.savefig("/home/userfs/d/ds1855/Desktop/project/GRU/roc_curve.png")
    plt.close()
    
    return test_loss, test_acc

def get_weighted_loss(class_counts):
    total = sum(class_counts)
    weights = [total / (6 * c) for c in class_counts]
    return nn.CrossEntropyLoss(weight=torch.tensor(weights))

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
print(f"{device.type} device is in use")

# Example usage (assuming data is available)
df = pd.read_csv('/home/userfs/d/ds1855/Desktop/project/Dataset/balanced_cefr_dataset.csv')
df = df.dropna()
text = df["padded_text"].tolist()
labels = df["label"].tolist()
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)
class_names = label_encoder.classes_
word2vec_model = KeyedVectors.load_word2vec_format('/home/userfs/d/ds1855/Desktop/project/Word2Vec/GoogleNews-vectors-negative300.bin.gz', binary=True)
dataset = CefrDataset(text, labels, word2vec_model)
train_size = int(0.8 * len(dataset))
val_size = int(0.1 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, test_size])
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = GRUModel().to(device)

# Calculate class counts
class_counts = [sum(1 for label in labels if label == i) for i in range(len(class_names))]
# Get the weighted loss function
criterion = get_weighted_loss(class_counts).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001) # Added weight decay to prevent overfitting
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
train_model(model, train_loader, val_loader, optimizer, criterion, scheduler)

# test_loss, test_acc = test_model(model, test_loader, criterion, class_names)
# print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
