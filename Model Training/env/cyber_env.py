class CyberEnv:
    def reward(self, state, action):
        label = int(state[-1])
        return 1 if action == label else -1