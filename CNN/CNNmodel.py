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
        # Convolutional layer
        self.conv1 = nn.Conv1d(in_channels=embedding_dim, out_channels=num_filters, kernel_size=kernel_size)
        # Fully connected layer
        self.fc1 = nn.Linear(num_filters, num_classes)
        self.activation_fn = activation_function

    def forward(self, x):
        # Get embeddings
        x = self.embedding(x)  # [batch_size, seq_length, embedding_dim]
        
        # Transpose the sequence length and embedding dimensions for convolution
        x = x.permute(0, 2, 1)  # [batch_size, embedding_dim, seq_length]
        
        # Convolution and ReLU activation
        x = self.conv1(x)  # [batch_size, num_filters, new_seq_length]
        x = self.activation_fn(x)
        
        # Max pooling over the sequence dimension
        x = torch.max(x, dim=2)[0]  # [batch_size, num_filters]
        
        # Fully connected layer for classification
        x = self.fc1(x)  # [batch_size, num_classes]
        
        return x
