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
from gensim.models import KeyedVectors

# Pre-trained Word2Vec embeddings
word2vec = KeyedVectors.load_word2vec_format('/users/ds1855/project/Word2Vec/GoogleNews-vectors-negative300.bin.gz', binary=True)
# Embedding matrix
vocab_size = len(word2vec.key_to_index)
embedding_dim = 300
embedding_matrix = np.zeros((vocab_size, embedding_dim))

for i, word in enumerate(word2vec.index_to_key):
    embedding_matrix[i] = word2vec[word]
embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)

dropout = 0.2

class LSTMTextClassifier(nn.Module):
    def __init__(self, activation_function = F.relu):
        super(LSTMTextClassifier, self).__init__()
        
        # Embedding layer initialized with pre-trained Word2Vec embeddings
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)
        
        # LSTM layer
        self.lstm = nn.LSTM(embedding_dim, 300, num_layers=3, dropout=dropout, batch_first=True)
        
        # Fully connected output layer
        self.fc1 = nn.Linear(300, 300)
        self.fc2 = nn.Linear(300, 6)
        
        # Dropout layer to prevent overfitting
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Pass through embedding layer
        x = self.embedding(x)
        
        # Pass through LSTM layer
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # We use the output from the last LSTM time step (h_n)
        out = self.dropout(h_n[-1])
        
        # Pass through the first fully connected layer
        out = self.fc1(out)
        
        # Pass through the second fully connected layer
        out = self.fc2(out)
        
        return out
