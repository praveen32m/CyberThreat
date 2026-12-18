import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("cicids2017_raw.csv")
df.columns = df.columns.str.strip()
df = df.replace([float("inf"), -float("inf")], 0)
df = df.dropna()

X = df.iloc[:, :10]   # first 10 features
y = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

scaler = MinMaxScaler()
X = scaler.fit_transform(X)

final = pd.DataFrame(X)
final["label"] = y.values

train, test = train_test_split(final, test_size=0.2, random_state=42)

train.to_csv("processed.csv", index=False)

print("Dataset ready")