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

class GRUTextClassifier(nn.Module):
    def __init__(self, activation_function = F.relu):
        super(GRUTextClassifier, self).__init__()
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)
        # GRU layer
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
        # Fully connected layer for classification
        self.fc = nn.Linear(hidden_size, num_classes)
        # Dropout to prevent overfitting
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # Embedding layer
        x = self.embedding(x)
        # GRU layer
        _, h_n = self.gru(x)
        # Pass the last hidden state through a fully connected layer
        x = self.dropout(h_n[-1])
        x = self.fc(x)
        return x
