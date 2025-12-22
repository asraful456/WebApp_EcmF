import sys
import os
import json
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader

# FIX: Tell Python to look in the current folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from nltk_utils import bag_of_words, tokenize, stem
from model import NeuralNet

with open('intents.json', 'r') as f:
    intents = json.load(f)

all_words, tags, xy = [], [], []
for intent in intents['intents']:
    tag = intent['tag']
    tags.append(tag)
    for pattern in intent['patterns']:
        w = tokenize(pattern)
        all_words.extend(w)
        xy.append((w, tag))

all_words = sorted(set([stem(w) for w in all_words if w not in ['?', '!', '.', ',']]))
tags = sorted(set(tags))

X_train, y_train = [], []
for (pattern_sentence, tag) in xy:
    bag = bag_of_words(pattern_sentence, all_words)
    X_train.append(bag)
    y_train.append(tags.index(tag))

X_train = np.array(X_train)
y_train = np.array(y_train)

class ChatDataset(Dataset):
    def __init__(self):
        self.n_samples = len(X_train)
        self.x_data = torch.from_numpy(X_train).float()
        self.y_data = torch.from_numpy(y_train).long()
    def __getitem__(self, index): return self.x_data[index], self.y_data[index]
    def __len__(self): return self.n_samples

model = NeuralNet(len(all_words), 8, len(tags))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
train_loader = DataLoader(dataset=ChatDataset(), batch_size=8, shuffle=True)

print("Starting training...")
for epoch in range(1000):
    for (words, labels) in train_loader:
        outputs = model(words)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if (epoch+1) % 200 == 0:
        print(f'Epoch [{epoch+1}/1000], Loss: {loss.item():.4f}')

data = {"model_state": model.state_dict(), "input_size": len(all_words), "hidden_size": 8, "output_size": len(tags), "all_words": all_words, "tags": tags}
torch.save(data, "data.pth")
print("Training complete! 'data.pth' has been created.")