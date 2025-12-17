import matplotlib.pyplot as plt
from trainer import train_dqn

# Run training OR load saved rewards
# If you already trained, run fewer episodes (e.g. 1000)
rewards = train_dqn(episodes=1500)

plt.figure(figsize=(8,5))
plt.plot(rewards)
plt.xlabel("Episodes")
plt.ylabel("Total Reward per Episode")
plt.title("Learning Curve: Reward vs Episodes (DQN Taxi)")
plt.grid(True)
plt.show()
