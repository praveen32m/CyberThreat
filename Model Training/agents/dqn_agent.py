import torch
import torch.nn as nn
import random
from collections import deque

class Net(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.net(x)

class Agent:
    def __init__(self, input_size):
        self.model = Net(input_size)
        self.target = Net(input_size)
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.memory = deque(maxlen=5000)
        self.gamma = 0.9

    def act(self, state):
        state = torch.FloatTensor(state[:-1])
        return torch.argmax(self.model(state)).item()

    def store(self, s, a, r, ns):
        self.memory.append((s, a, r, ns))

    def train(self):
        if len(self.memory) < 64:
            return

        batch = random.sample(self.memory, 64)

        for s, a, r, ns in batch:
            s = torch.FloatTensor(s[:-1])
            ns = torch.FloatTensor(ns[:-1])

            q = self.model(s)[a]
            next_q = torch.max(self.target(ns))
            target = r + self.gamma * next_q

            loss = (q - target.detach()) ** 2

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.target.load_state_dict(self.model.state_dict())