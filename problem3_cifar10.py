

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time

# ============================================
# TRANSFORMS
# ============================================
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
test  = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train, batch_size=64, shuffle=True)
test_loader  = DataLoader(test, batch_size=64)

# Flatten CIFAR images: 3×32×32 = 3072
INPUT_SIZE = 3 * 32 * 32

# ============================================
# MODEL A — ONE HIDDEN LAYER (512)
# ============================================
class CIFARNet1(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_SIZE, 512)
        self.fc2 = nn.Linear(512, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(-1, INPUT_SIZE)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# ============================================
# MODEL B — THREE HIDDEN LAYERS
# ============================================
class CIFARNet3(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(INPUT_SIZE, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )
    def forward(self, x):
        x = x.view(-1, INPUT_SIZE)
        return self.model(x)

# ============================================
# TRAIN FUNCTION
# ============================================
def train_model(model, epochs=10):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    start = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for X, y in train_loader:
            optimizer.zero_grad()
            preds = model(X)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = preds.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()

        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss:.3f} | Train Acc: {acc:.2f}%")

    duration = time.time() - start
    return duration

# ============================================
# EVALUATE MODEL
# ============================================
def eval_model(model):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in test_loader:
            preds = model(X)
            _, predicted = preds.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
    return 100 * correct / total

# ============================================
# RUN MODEL A
# ============================================
print("\n===== MODEL A (1 hidden layer) =====")
modelA = CIFARNet1()
timeA = train_model(modelA, epochs=15)
accA = eval_model(modelA)

print(f"Training Time: {timeA:.2f} sec | Test Accuracy: {accA:.2f}%")

# ============================================
# RUN MODEL B (DEEP MODEL)
# ============================================
print("\n===== MODEL B (3 hidden layers) =====")
modelB = CIFARNet3()
timeB = train_model(modelB, epochs=300)
accB = eval_model(modelB)

print(f"Training Time: {timeB:.2f} sec | Test Accuracy: {accB:.2f}%")


