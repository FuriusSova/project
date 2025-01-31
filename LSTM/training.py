import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
from LSTMW2V import LSTMTextClassifier

@torch.no_grad()
def validate():
	classifier.eval()
	total_loss_val, total_correct_val, total_samples_val = 0, 0, 0
	for texts, labels in val_loader:
		texts, labels = texts.to(device), labels.to(device)
		y_pred = classifier.forward(texts)
		val_loss = lossFn(y_pred, labels)

		_, predicted = torch.max(y_pred, 1)
		total_loss_val += val_loss.item() * texts.size(0)
		total_samples_val += labels.size(0)
		total_correct_val += (predicted == labels).sum().item()

	return {"val_loss": total_loss_val / total_samples_val, "val_acc": total_correct_val / total_samples_val}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
df = pd.read_csv('/users/ds1855/project/LSTM/cefr_leveled_texts.csv')
texts = df["text"].tolist()
labels = df["label"].tolist()

# Convert text to a list of tokens (you can use more advanced tokenization methods)
vectorizer = CountVectorizer()

# Convert text data into a matrix of token counts
X = vectorizer.fit_transform(texts).toarray()

# Convert labels to a tensor
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(labels)

# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train_tensor = torch.tensor(X_train, dtype=torch.long)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
X_test_tensor = torch.tensor(X_test, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
val_dataset = TensorDataset(X_test_tensor, y_test_tensor)

batch_size = 32

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
val_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

classifier = LSTMTextClassifier().to(device)
optimizer = optim.Adam(classifier.parameters(), lr=0.001)
lossFn = nn.CrossEntropyLoss()
epochs = 10

# Train loop
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []
best_val_loss = float('inf')
for i in range(epochs):
	print(f"Epoch {i}")
	classifier.train()
	total_loss_train, total_correct_train, total_samples_train = 0, 0, 0
	for texts, labels in train_loader:
		print("working loop")
		texts, labels = texts.to(device), labels.to(device)
		optimizer.zero_grad()
		y_pred = classifier.forward(texts)
		loss = lossFn(y_pred, labels)
		loss.backward() 
		optimizer.step()

		_, predicted = torch.max(y_pred, 1)
		total_loss_train += loss.item() * texts.size(0)
		total_samples_train += labels.size(0)
		total_correct_train += (predicted == labels).sum().item()
		
	val_results = validate()
	val_loss = val_results["val_loss"]
	val_acc = val_results["val_acc"]

	train_losses.append(total_loss_train / total_samples_train)
	train_accuracies.append(total_correct_train / total_samples_train)
	val_losses.append(val_loss)
	val_accuracies.append(val_acc)
	
	print(f"Epoch {i} - train loss: {loss}, val loss: {val_loss}, val_acc: {val_acc}")

# Test loop
classifier.eval()
total_loss_test, total_correct_test, total_samples_test = 0, 0, 0
for texts, labels in test_loader:
	texts, labels = texts.to(device), labels.to(device)
	y_pred = classifier.forward(texts)
	test_loss = lossFn(y_pred, labels)

	_, predicted = torch.max(y_pred, 1)
	total_loss_test += test_loss.item() * texts.size(0)
	total_samples_test += labels.size(0)
	total_correct_test += (predicted == labels).sum().item()

print(f"Final test accuracy: {total_correct_test / total_samples_test}, test loss: {total_loss_test / total_samples_test}")

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train')
plt.plot(val_losses, label='Validation')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot accuracy curves
plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train')
plt.plot(val_accuracies, label='Validation')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.savefig('./plot.png')