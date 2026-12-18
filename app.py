
import os
import torch
import random
import torch.nn as nn
import numpy as np
import pandas as pd
import psutil
from flask import Flask, render_template, request
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "cicids2017_raw.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__)

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df = df.replace([np.inf, -np.inf], 0)
df = df.dropna()
df = df.sample(2000, random_state=42)

label_col = [col for col in df.columns if col.lower() == "label"][0]

y = df[label_col].apply(lambda x: 0 if x == "BENIGN" else 1)
X_raw = df.drop(columns=[label_col]).iloc[:, :20]
feature_names = list(X_raw.columns)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_raw)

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

agents = []
for i in range(1, 4):
    model = DQN(X_scaled.shape[1])
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"agent_{i}.pth"), map_location=torch.device('cpu')))
    model.eval()
    agents.append(model)

def ensemble_predict(sample_scaled):
    predictions = []
    probs = []
    with torch.no_grad():
        for model in agents:
            output = model(sample_scaled)
            probability = torch.softmax(output, dim=1)
            attack_prob = probability[0][1].item()
            probs.append(attack_prob)
            pred = torch.argmax(output, dim=1).item()
            predictions.append(pred)
    final_prob = sum(probs) / len(probs)
    final_pred = 1 if final_prob > 0.5 else 0
    return predictions, probs, final_prob, final_pred
import random

def generate_suggestion(features, attack):

    attack_suggestions = []
    normal_suggestions = []

    if attack:

        if features['Flow Packets/s'] > 5000:
            attack_suggestions.append("High packet rate detected. Possible DDoS activity. Enable rate limiting.")

        if features['Flow Bytes/s'] > 1000000:
            attack_suggestions.append("Large data transfer detected. Monitor for potential data exfiltration.")

        if features['Destination Port'] not in [80, 443, 53]:
            attack_suggestions.append("Unusual destination port detected. Verify the service running on this port.")

        if features['Flow Duration'] > 10000000:
            attack_suggestions.append("Long network session detected. Inspect connection logs.")

        if features['Fwd Packet Length Std'] > 500:
            attack_suggestions.append("Irregular forward packet sizes detected. Possible malicious traffic.")

        if features['Bwd Packet Length Std'] > 500:
            attack_suggestions.append("Irregular backward packet sizes detected. Inspect server responses.")

        if features['Flow IAT Std'] > 100000:
            attack_suggestions.append("Unstable packet intervals detected. Possible automated attack traffic.")

        if not attack_suggestions:
            attack_suggestions.append("Suspicious traffic detected. Investigate firewall and IDS alerts.")

        return random.choice(attack_suggestions)

    else:

        normal_suggestions = [
            "Traffic pattern appears normal. Continue monitoring.",
            "No abnormal packet behavior detected.",
            "Network communication looks stable.",
            "All traffic features fall within normal limits.",
            "System operating under normal network conditions.",
            "No malicious indicators detected in this flow."
        ]

        return random.choice(normal_suggestions)
    
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/manual")
def manual_page():
    return render_template("manual.html", features=feature_names)

@app.route("/manual_predict", methods=["POST"])
def manual_predict():
    data = request.form
    input_values = [float(data[f]) for f in feature_names]

    input_scaled = scaler.transform([input_values])
    sample_scaled = torch.FloatTensor(input_scaled)

    predictions, probs, final_prob, final_pred = ensemble_predict(sample_scaled)
    raw_features = dict(zip(feature_names, input_values))
    suggestion = generate_suggestion(raw_features, final_pred)

    return render_template(
        "manual.html",
        features=feature_names,
        result="ATTACK" if final_pred else "NORMAL",
        confidence=round(final_prob, 3),
        agent_votes=predictions,
        model1_conf=round(probs[0], 3),
        model2_conf=round(probs[1], 3),
        model3_conf=round(probs[2], 3),
        suggestion=suggestion
    )

@app.route("/upload_dataset", methods=["GET","POST"])
def upload_dataset():

    if request.method == "POST":

        file = request.files["dataset"]

        if file.filename != "":

            df_new = pd.read_csv(file)
            df_new.columns = df_new.columns.str.strip()
            df_new = df_new.replace([np.inf, -np.inf], 0)
            df_new = df_new.dropna()

            row = df_new.iloc[0]

            input_values = [row[f] for f in feature_names]

            input_scaled = scaler.transform([input_values])
            sample_scaled = torch.FloatTensor(input_scaled)

            predictions, probs, final_prob, final_pred = ensemble_predict(sample_scaled)
            

            raw_features = {f: row[f] for f in feature_names}

            suggestion = generate_suggestion(raw_features, final_pred)

            return render_template(
                "upload_result.html",
                features=raw_features,
                result="ATTACK" if final_pred else "NORMAL",
                confidence=round(final_prob,3),
                model1_conf=round(probs[0],3),
                model2_conf=round(probs[1],3),
                model3_conf=round(probs[2],3),
                suggestion=suggestion
            )

    return render_template("upload.html")

@app.route("/dataset")
def dataset_mode():
    idx = np.random.randint(0, len(X_scaled))

    sample_scaled = torch.FloatTensor(X_scaled[idx]).unsqueeze(0)
    raw_features = X_raw.iloc[idx].to_dict()

    predictions, probs, final_prob, final_pred = ensemble_predict(sample_scaled)

    suggestion = generate_suggestion(raw_features, final_pred)

    return render_template(
        "dataset.html",
        features=raw_features,
        result="ATTACK" if final_pred else "NORMAL",
        confidence=round(final_prob, 3),
        model1_conf=round(probs[0], 3),
        model2_conf=round(probs[1], 3),
        model3_conf=round(probs[2], 3),
        suggestion=suggestion
    )

import psutil
import time
import numpy as np
import torch

def get_live_features():

    net1 = psutil.net_io_counters()
    t1 = time.time()

    time.sleep(1)

    net2 = psutil.net_io_counters()
    t2 = time.time()

    duration = t2 - t1

    bytes_sent = net2.bytes_sent - net1.bytes_sent
    bytes_recv = net2.bytes_recv - net1.bytes_recv

    packets_sent = net2.packets_sent - net1.packets_sent
    packets_recv = net2.packets_recv - net1.packets_recv

    total_packets = packets_sent + packets_recv
    total_bytes = bytes_sent + bytes_recv

    flow_bytes_per_sec = total_bytes / max(duration,1)
    flow_packets_per_sec = total_packets / max(duration,1)

    fwd_mean = bytes_sent / max(packets_sent,1)
    bwd_mean = bytes_recv / max(packets_recv,1)

    features = [
        80,
        packets_sent,
        bytes_sent,
        bytes_sent,
        fwd_mean,
        fwd_mean,
        0,
        bytes_recv,
        bwd_mean,
        bwd_mean,
        0,
        packets_recv,
        bytes_recv,
        duration,
        flow_bytes_per_sec,
        flow_packets_per_sec,
        duration,
        0,
        duration,
        0
    ]

    return np.array(features).reshape(1,-1), bytes_sent, bytes_recv, packets_sent, packets_recv

@app.route("/live")
def live_mode():

    live_features, bytes_sent, bytes_recv, packets_sent, packets_recv = get_live_features()

    scaled = scaler.transform(live_features)

    sample_scaled = torch.FloatTensor(scaled)

    predictions, probs, final_prob, final_pred = ensemble_predict(sample_scaled)

    feature_dict = dict(zip(feature_names, live_features[0]))

    return render_template(
        "live.html",
        bytes_sent=bytes_sent,
        bytes_received=bytes_recv,
        packets_sent=packets_sent,
        packets_received=packets_recv,
        result="ATTACK" if final_pred else "NORMAL",
        confidence=round(final_prob,3),
        model1_conf=round(probs[0],3),
        model2_conf=round(probs[1],3),
        model3_conf=round(probs[2],3),
        features=feature_dict
    )
if __name__ == "__main__":
    app.run(debug=True)
