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

class LSTMTextClassifier(nn.Module):
    def __init__(self, activation_function = F.relu):
        super(LSTMTextClassifier, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=padding_idx)
        
        # LSTM layer
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, dropout=dropout, batch_first=True)
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_dim, output_dim)
        
        # Dropout layer to prevent overfitting
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pass through embedding layer
        x = self.embedding(x)
        
        # Pass through LSTM layer
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # We use the output from the last LSTM time step (h_n)
        out = self.dropout(h_n[-1])
        
        # Pass through the fully connected layer
        out = self.fc(out)
        
        return out
