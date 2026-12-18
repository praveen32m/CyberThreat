import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# -------------------------
# 1. PATH SETUP (SAFE)
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "cicids2017_raw.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

print("Loading dataset...")

# -------------------------
# 2. LOAD + PREPROCESS
# -------------------------
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Clean
df = df.replace([np.inf, -np.inf], 0)
df = df.dropna()

# Optional: reduce size for faster training
df = df.sample(10000, random_state=42)

# Binary classification
label_col = None
for col in df.columns:
    if col.lower() == "label":
        label_col = col
        break

if label_col is None:
    raise ValueError("Label column not found")

y = df[label_col].apply(lambda x: 0 if x == "BENIGN" else 1)
X = df.drop(columns=[label_col])

# Use first 20 features for stability
X = X.iloc[:, :20]

scaler = MinMaxScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Dataset ready")
print("Train shape:", X_train.shape)

# -------------------------
# 3. DQN NETWORK
# -------------------------
class DQN(nn.Module):
    def __init__(self, input_size):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.net(x)


# -------------------------
# 4. TRAIN FUNCTION
# -------------------------
def train_agent(agent_id):

    model = DQN(X_train.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    X_tensor = torch.FloatTensor(X_train)
    y_tensor = torch.LongTensor(y_train.values)

    batch_size = 128
    epochs = 5

    print(f"\nTraining Agent {agent_id}...")

    for epoch in range(epochs):

        permutation = torch.randperm(X_tensor.size()[0])
        total_loss = 0

        for i in range(0, X_tensor.size()[0], batch_size):

            indices = permutation[i:i+batch_size]
            batch_x = X_tensor[indices]
            batch_y = y_tensor[indices]

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

    # Save model
    torch.save(model.state_dict(),
               os.path.join(MODEL_DIR, f"agent_{agent_id}.pth"))

    print(f"Agent {agent_id} training complete.\n")


# -------------------------
# 5. TRAIN MULTIPLE AGENTS
# -------------------------
for agent_id in range(1, 4):
    train_agent(agent_id)

print("All agents trained successfully.")