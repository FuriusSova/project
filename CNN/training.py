import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import torch.nn.functional as F
import numpy as np
from CNN.CNNmodel import GRUTextClassifier

@torch.no_grad()
def validate():
	classifier.eval()
	total_samples_val = 0
	total_correct_val = 0
	total_loss_val = 0
	for images, labels in val_loader:
		images = images.to(device)
		labels = labels.to(device)
		y_pred = classifier.forward(images)
		_, predicted = torch.max(y_pred, 1)
		val_loss = lossFn(y_pred, labels)
		total_loss_val += val_loss.item() * images.size(0)
		total_samples_val += labels.size(0)
		total_correct_val += (predicted == labels).sum().item()

	return {"val_loss": total_loss_val / total_samples_val, "val_acc": total_correct_val / total_samples_val}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Sample data: A list of text samples and labels (e.g., 0 or 1 for binary classification)
texts = ["I love programming", "I hate bugs", "Coding is fun", "Debugging is hard"]
labels = [1, 0, 1, 0]  # Example labels for binary classification

# Convert text to a list of tokens (you can use more advanced tokenization methods)
vectorizer = CountVectorizer()

# Convert text data into a matrix of token counts
X = vectorizer.fit_transform(texts).toarray()

# Convert labels to a tensor
y = np.array(labels)

# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_dataset =  # train dataset
test_dataset = # test dataset
val_dataset = # validation dataset

batch_size = 32

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)
val_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

classifier = GRUTextClassifier().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(classifier.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.1) # ??????????????????
lossFn = nn.CrossEntropyLoss()
epochs = 501

train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []
best_val_loss = float('inf')
for i in range(epochs):
	classifier.train()
	total_samples_train = 0
	total_correct_train = 0
	total_loss_train = 0
	for images, labels in train_loader:
		images = images.to(device)
		labels = labels.to(device)
		optimizer.zero_grad()
		y_pred = classifier.forward(images)
		_, predicted = torch.max(y_pred, 1)
		loss = lossFn(y_pred, labels)
		total_loss_train += loss.item() * images.size(0)
		total_samples_train += labels.size(0)
		total_correct_train += (predicted == labels).sum().item()
		loss.backward() 
		optimizer.step()
		
	val_results = validate()
	val_loss = val_results["val_loss"]
	val_acc = val_results["val_acc"]

	# if val_loss < best_val_loss:
	# 	best_val_loss = val_loss
	# 	torch.save(classifier.state_dict(), "./trained_model.pt")

	train_losses.append(total_loss_train / total_samples_train)
	train_accuracies.append(total_correct_train / total_samples_train)
	val_losses.append(val_loss)
	val_accuracies.append(val_acc)

	scheduler.step()
	
	if i % 10 == 0:
		print(f"Epoch {i} - train loss: {loss}, val loss: {val_loss}, val_acc: {val_acc}, lr: {scheduler.get_last_lr()}")

total_samples_test = 0
total_correct_test = 0
total_loss_test = 0
for images, labels in test_loader:
	classifier.eval()
	images = images.to(device)
	labels = labels.to(device)
	y_pred = classifier.forward(images)
	_, predicted = torch.max(y_pred, 1)
	val_loss = lossFn(y_pred, labels)
	total_loss_test += val_loss.item() * images.size(0)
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