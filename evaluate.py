# evaluate.py
import torch
import numpy as np
from custom_taxi_v3_random import CustomTaxiV3Env
from trainer import QNetwork


def evaluate_dqn(episodes=100):
    env = CustomTaxiV3Env()

    obs_dim = 7
    action_dim = 6

    # Load trained model
    q_net = QNetwork(obs_dim, action_dim)
    q_net.load_state_dict(torch.load("dqn_taxi_final.pth"))
    q_net.eval()

    success = 0
    rewards = []
    steps_list = []

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done:
            # Greedy action (no exploration)
            with torch.no_grad():
                action = q_net(torch.tensor(state, dtype=torch.float32)).argmax().item()

            next_state, reward, done, _, _ = env.step(action)
            state = next_state

            total_reward += reward
            steps += 1

            if steps > 200:  # safety cutoff
                break

        rewards.append(total_reward)
        steps_list.append(steps)

        if total_reward >= 50:   # successful dropoff gives +50
            success += 1

        print(f"Episode {ep} | Reward: {total_reward} | Steps: {steps}")

    print("\n========== Evaluation Summary ==========")
    print(f"Success Rate: {success}/{episodes} ({success/episodes*100:.1f}%)")
    print(f"Average Reward: {np.mean(rewards):.2f}")
    print(f"Average Steps: {np.mean(steps_list):.1f}")

    return success, rewards, steps_list


if __name__ == "__main__":
    evaluate_dqn(episodes=100)
