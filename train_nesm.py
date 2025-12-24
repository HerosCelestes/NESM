import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from env_multimodal import MultimodalEnv

print(" Démarrage de l’entraînement NESM...")

# Paramètres
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_episodes = 100
gamma = 0.99
lr = 1e-3

# Environnement
env = MultimodalEnv()
obs, _ = env.reset() 
n_obs = env.n_sensors
n_actions = env.n_actions

# Modèle NESM simplifié (MLP)
class NESMCore(nn.Module):
    def __init__(self, input_size, output_size):
        super(NESMCore, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, output_size)
        )
    def forward(self, x):
        return self.net(x)

model = NESMCore(n_obs, n_actions).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
loss_fn = nn.MSELoss()

reward_log = []

for ep in range(n_episodes):
    obs, _ = env.reset()  
    s = torch.tensor(obs, dtype=torch.float32).to(device)
    total_reward = 0

    for step in range(env.max_steps):
        with torch.no_grad():
            logits = model(s)
            action = torch.argmax(logits).item()

        next_obs, reward, terminated, truncated, _ = env.step(action)  
        done = terminated or truncated
        total_reward += reward

        next_s = torch.tensor(next_obs, dtype=torch.float32).to(device)

        target = reward + gamma * torch.max(model(next_s)).detach()
        output = model(s)[action]
        loss = loss_fn(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        s = next_s
        if done:
            break

    reward_log.append(total_reward)
    if (ep + 1) % 10 == 0:
        print(f"Épisode {ep+1} | Reward total : {total_reward:.2f}")

# Export des résultats
import pandas as pd
df = pd.DataFrame({"episode": list(range(1, n_episodes+1)), "reward": reward_log})
df.to_csv("nesm_training_log.csv", index=False)

import matplotlib.pyplot as plt
plt.plot(df["episode"], df["reward"])
plt.title("Courbe de Reward NESM")
plt.xlabel("Épisode")
plt.ylabel("Reward total")
plt.grid(True)
plt.savefig("nesm_training_plot.png")
plt.show()


'''
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from env_multimodal import MultimodalEnv

print(" Démarrage de l’entraînement NESM...")

# Paramètres
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_episodes = 100
gamma = 0.99
lr = 1e-3

# Environnement
env = MultimodalEnv()
obs, _ = env.reset()
n_obs = env.n_sensors
n_actions = env.n_actions

# Modèle NESM simplifié (MLP)
class NESMCore(nn.Module):
    def __init__(self, input_size, output_size):
        super(NESMCore, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, output_size)
        )
    def forward(self, x):
        return self.net(x)

model = NESMCore(n_obs, n_actions).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
loss_fn = nn.MSELoss()

reward_log = []

for ep in range(n_episodes):
    obs, _ = env.reset()
    s = torch.tensor(obs, dtype=torch.float32).to(device)
    total_reward = 0

    for step in range(env.max_steps):
        with torch.no_grad():
            logits = model(s)
            action = torch.argmax(logits).item()

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward

        next_s = torch.tensor(next_obs, dtype=torch.float32).to(device)

        target = reward + gamma * torch.max(model(next_s)).detach()
        output = model(s)[action]
        loss = loss_fn(output, target)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        s = next_s
        if done:
            break

    reward_log.append(total_reward)
    if (ep + 1) % 10 == 0:
        print(f"Épisode {ep+1} | Reward total : {total_reward:.2f}")

# Export des résultats
import pandas as pd
df = pd.DataFrame({"episode": list(range(1, n_episodes+1)), "reward": reward_log})
df.to_csv("nesm_training_log.csv", index=False)

import matplotlib.pyplot as plt
plt.plot(df["episode"], df["reward"])
plt.title("Courbe de Reward NESM")
plt.xlabel("Épisode")
plt.ylabel("Reward total")
plt.grid(True)
plt.savefig("nesm_training_plot.png")
plt.show()
'''