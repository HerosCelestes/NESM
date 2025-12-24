# NESM Project – Multimodal Synthetic Environment (Gym-like)
# Auteur : Dr. Serge Stéphane AMAN
# Objectif : Créer un environnement simplifié de perception/action
# ==========================================================

import numpy as np
# import gym
# from gym import spaces
import gymnasium as gym
from gymnasium import spaces

class MultimodalEnv(gym.Env):
    """Environnement sensoriel synthétique pour NESM."""
    metadata = {'render.modes': ['human']}

    def __init__(self, n_sensors=4, n_actions=3, max_steps=200):
        super(MultimodalEnv, self).__init__()
        self.n_sensors = n_sensors  # vision, audition, toucher, proprioception
        self.n_actions = n_actions
        self.max_steps = max_steps
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(n_sensors,), dtype=np.float32)
        self.action_space = spaces.Discrete(n_actions)
        self.step_count = 0
        self.state = np.zeros(n_sensors, dtype=np.float32)
        self.target = np.random.uniform(-1, 1, n_sensors)
    """
    def reset(self):
        self.step_count = 0
        self.state = np.random.uniform(-1, 1, self.n_sensors)
        self.target = np.random.uniform(-1, 1, self.n_sensors)
        return self.state
    """
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.state = np.random.uniform(-1, 1, self.n_sensors)
        self.target = np.random.uniform(-1, 1, self.n_sensors)
        return self.state, {}
        
    """
    def step(self, action):
    # Action : direction vers la cible (adaptée à n_sensors ≠ n_actions)
        direction = np.zeros(self.n_sensors)
        direction[:min(self.n_actions, self.n_sensors)] = np.eye(self.n_actions)[action][:min(self.n_actions, self.n_sensors)]
        self.state += 0.1 * (direction - 0.5)
        
        reward = -np.linalg.norm(self.state - self.target)
        self.step_count += 1
        terminated = reward > -0.05
        truncated = self.step_count >= self.max_steps
        info = {"energy": np.linalg.norm(self.state), "target": self.target}
        return self.state, reward, terminated, truncated, info
    """
    def step(self, action):
        direction = np.zeros(self.n_sensors)
        direction[:min(self.n_actions, self.n_sensors)] = np.eye(self.n_actions)[action][:min(self.n_actions, self.n_sensors)]
        old_state = self.state.copy()
        self.state += 0.1 * (direction - 0.5)
        self.state = np.clip(self.state, -1.0, 1.0)
        old_distance = np.linalg.norm(old_state - self.target)
        new_distance = np.linalg.norm(self.state - self.target)
        # SYSTÈME DE RÉCOMPENSE SIMPLIFIÉ ET PUISSANT
        improvement = old_distance - new_distance
        if new_distance < 0.05:
            # SUCCÈS : Gros bonus
            reward = 100.0
            terminated = True
        elif improvement > 0:
            # PROGRÈS : Récompense l'amélioration
            reward = improvement * 50.0 + 1.0  # Bonus constant pour encouragement
            terminated = False
        else:
            # RÉGRESSION : Légère pénalité
            reward = improvement * 10.0 - 0.5  # Pénalité réduite
            terminated = False
        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        info = {"distance": new_distance, "improvement": improvement}
        return self.state, reward, terminated, truncated, info
    
    def render(self, mode='human'):
        print(f"Step {self.step_count}: State={self.state}, Target={self.target}")

    def close(self):
        pass

# Bloc de test à la fin
if __name__ == "__main__":
    env = MultimodalEnv()
    obs, _ = env.reset()
    print("Initial Observation:", obs)

    for step in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {step+1} | Action: {action} | Reward: {reward:.3f} | Obs: {obs}")
        if terminated or truncated:
            print("Episode terminé.")
            break
