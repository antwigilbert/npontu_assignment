import pandas as pd
from io import StringIO
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim

# Load data 
df = pd.read_csv('IRIS.csv') 

# Preprocessing: Map labels to integers
species_map = {'Iris-setosa':0, 'Iris-versicolor':1, 'Iris-virginica':2}
df['species'] = df['species'].map(species_map)

# Features and Labels
X = df.iloc[:, :-1].values # Features
y = df.iloc[:, -1].values #Labels

# Train-Test Split (80/20)
np.random.seed(42) # For reproducibility
indices = np.arange(len(y))
np.random.shuffle(indices)
train_size = int(0.8 * len(y))
train_idx, test_idx = indices[:train_size], indices[train_size:]

# Create Datasets and Loaders
class IrisDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
train_loader = DataLoader(IrisDataset(X[train_idx], y[train_idx]), batch_size=32, shuffle=True)
test_loader = DataLoader(IrisDataset(X[test_idx], y[test_idx]), batch_size=32, shuffle=False)

# Define Model
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
    
model = SimpleNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Train Model
for epoch in range(50):
    model.train()
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# Evaluate Model
model.eval()
correct, total = 0, 0
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {correct / total * 100:.2f}%")

# Save Model
torch.save(model.state_dict(), 'iris_model.pth')