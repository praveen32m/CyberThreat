from .dqn_agent import Agent
from env.cyber_env import CyberEnv
import torch

class AgentManager:
    def __init__(self, input_size):
        self.env = CyberEnv()
        self.agents = [
            Agent(input_size),
            Agent(input_size),
            Agent(input_size)
        ]

    def train_step(self, state):
        actions = []
        for agent in self.agents:
            action = agent.act(state)
            reward = self.env.reward(state, action)
            agent.store(state, action, reward, state)
            agent.train()
            actions.append(action)
        return sum(actions)/len(actions)

    def save_models(self):
        for i, agent in enumerate(self.agents):
            torch.save(agent.model.state_dict(), f"models/agent{i+1}.pth")