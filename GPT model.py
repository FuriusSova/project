from transformers import GPT2Tokenizer, GPT2Model
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from datasets import load_dataset