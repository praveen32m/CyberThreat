import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# -------------------------
# PATH
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "cicids2017_raw.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

df = df.replace([np.inf, -np.inf], 0)
df = df.dropna()

df = df.sample(10000, random_state=42)

label_col = [col for col in df.columns if col.lower() == "label"][0]

y = df[label_col].apply(lambda x: 0 if x == "BENIGN" else 1)
X = df.drop(columns=[label_col])
X = X.iloc[:, :20]

scaler = MinMaxScaler()
X = scaler.fit_transform(X)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_test = torch.FloatTensor(X_test)

# -------------------------
# MODEL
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
# LOAD & EVALUATE
# -------------------------
predictions = []

for agent_id in range(1, 4):
    model = DQN(X_test.shape[1])
    model.load_state_dict(
        torch.load(os.path.join(MODEL_DIR, f"agent_{agent_id}.pth"))
    )
    model.eval()

    with torch.no_grad():
        outputs = model(X_test)
        preds = torch.argmax(outputs, dim=1).numpy()
        predictions.append(preds)

# Majority voting
final_preds = np.round(np.mean(predictions, axis=0)).astype(int)

print("Accuracy:", accuracy_score(y_test, final_preds))
print(classification_report(y_test, final_preds))