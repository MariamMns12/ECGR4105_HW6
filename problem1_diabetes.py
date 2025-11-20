

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import time

# ============================================================
# LOAD DATA
# ============================================================
df = pd.read_csv("data/diabetes.csv")

X = df.drop(columns=["Outcome"]).values
y = df["Outcome"].values

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-validation split (80/20)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=42, shuffle=True
)

# Convert to tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

train_ds = TensorDataset(X_train_t, y_train_t)
val_ds = TensorDataset(X_val_t, y_val_t)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)

# ============================================================
# NEURAL NETWORK
# ============================================================
class DiabetesNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(8, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)

model = DiabetesNN()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# TRAIN THE MODEL
# ============================================================
epochs = 50
train_losses = []
val_losses = []

for epoch in range(epochs):
    model.train()
    epoch_train_loss = 0

    for Xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        epoch_train_loss += loss.item()

    model.eval()
    epoch_val_loss = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            preds = model(Xb)
            loss = criterion(preds, yb)
            epoch_val_loss += loss.item()

    train_losses.append(epoch_train_loss / len(train_loader))
    val_losses.append(epoch_val_loss / len(val_loader))

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_losses[-1]:.4f} | Val Loss: {val_losses[-1]:.4f}")

# ============================================================
# EVALUATION
# ============================================================
model.eval()
with torch.no_grad():
    y_pred = (model(X_val_t) >= 0.5).float().numpy().flatten()

acc = accuracy_score(y_val, y_pred)
prec = precision_score(y_val, y_pred)
rec = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print("\nNeural Network Results:")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)

# ============================================================
# BASELINE MODELS (LOGISTIC REGRESSION + SVM)
# ============================================================
log_reg = LogisticRegression(max_iter=2000)
log_reg.fit(X_train, y_train)
log_pred = log_reg.predict(X_val)

svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_val)

print("\nLogistic Regression Accuracy:", accuracy_score(y_val, log_pred))
print("SVM Accuracy:", accuracy_score(y_val, svm_pred))

# ============================================================
# PLOT LOSSES
# ============================================================
plt.figure(figsize=(8,5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss - Diabetes NN")

plt.legend()
plt.show()

