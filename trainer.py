# trainer.py
# DQN training for CustomTaxiV3Env
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

from custom_taxi_v3_random import CustomTaxiV3Env


# -------------------------
# Q-Network
# -------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# Replay buffer
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32)
        )

    def __len__(self):
        return len(self.buffer)


# -------------------------
# Training Loop
# -------------------------
def train_dqn(episodes=5000):
    env = CustomTaxiV3Env()
    obs_dim = 7
    action_dim = 6

    q_net = QNetwork(obs_dim, action_dim)
    target_q_net = QNetwork(obs_dim, action_dim)
    target_q_net.load_state_dict(q_net.state_dict())

    optimizer = optim.Adam(q_net.parameters(), lr=0.001)
    buffer = ReplayBuffer()

    gamma = 0.99
    batch_size = 64
    epsilon = 1.0
    epsilon_decay = 0.999
    epsilon_min = 0.05
    update_target_every = 200

    total_steps = 0

    reward_history = []

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0

        done = False
        while not done:
            total_steps += 1

            # Epsilon-greedy
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = q_net(torch.tensor(state, dtype=torch.float32)).argmax().item()

            next_state, reward, done, _, _ = env.step(action)
            total_reward += reward

            buffer.push(state, action, reward, next_state, done)
            state = next_state

            # Training if buffer has enough samples
            if len(buffer) > batch_size:
                states, actions, rewards, next_states, dones = buffer.sample(batch_size)

                q_values = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q = target_q_net(next_states).max(1)[0]
                    target = rewards + gamma * next_q * (1 - dones)

                loss = nn.MSELoss()(q_values, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # Update target network
            if total_steps % update_target_every == 0:
                target_q_net.load_state_dict(q_net.state_dict())

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        reward_history.append(total_reward)

        print(f"Episode {ep} | Reward: {total_reward} | Epsilon: {epsilon:.3f}")

        # Save model occasionally
        if ep % 500 == 0 and ep > 0:
            torch.save(q_net.state_dict(), "dqn_taxi.pth")

    torch.save(q_net.state_dict(), "dqn_taxi_final.pth")
    print("Training complete.")
    return reward_history


if __name__ == "__main__":
    train_dqn(episodes=1500)
