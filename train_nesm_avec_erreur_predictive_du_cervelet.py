# erreur prédictive du cervelet
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from nesm_core import NESM
from env_multimodal import MultimodalEnv

class NESMTrainer:
    def __init__(self, state_dim=4, act_dim=3, hidden_dim=32, lr=1e-3):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NESM(state_dim, act_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # Critères de loss
        self.policy_criterion = nn.CrossEntropyLoss()
        self.value_criterion = nn.MSELoss()
        self.prediction_criterion = nn.MSELoss()  # Pour l'erreur prédictive du cervelet
        
        self.env = MultimodalEnv()
        
    def compute_compound_loss(self, policy, value, s_pred, s_next, actions, rewards, 
                            pred_weight=0.1, entropy_weight=0.01):
        """
        Loss composite qui combine:
        - Loss politique standard
        - Loss de valeur 
        - Erreur prédictive du cervelet
        - Régularisation par entropie
        """
        
        # 1. Loss politique standard (REINFORCE)
        policy_loss = self.policy_criterion(policy, actions)
        
        # 2. Loss de valeur
        value_loss = self.value_criterion(value.squeeze(), rewards)
        
        # 3. Loss prédictive du cervelet (NOUVEAU)
        prediction_loss = self.prediction_criterion(s_pred, s_next)
        
        # 4. Régularisation par entropie
        dist = torch.distributions.Categorical(policy)
        entropy = dist.entropy().mean()
        
        # Loss composite
        total_loss = (policy_loss + 
                     value_loss + 
                     pred_weight * prediction_loss - 
                     entropy_weight * entropy)
        
        return total_loss, {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'prediction_loss': prediction_loss.item(),
            'entropy': entropy.item(),
            'total_loss': total_loss.item()
        }
    
    def train_episode(self):
        """Entraîne sur un épisode complet"""
        obs, _ = self.env.reset()
        s = torch.tensor(obs, dtype=torch.float32).to(self.device)
        h_prev = torch.zeros(1, self.model.basal.policy.in_features).to(self.device)
        
        states, policies, values, predictions, actions_list, rewards_list = [], [], [], [], [], []
        
        episode_reward = 0
        done = False
        step = 0
        
        while not done and step < 1000:
            # Forward pass
            policy, value, s_pred, h_prev = self.model(s, h_prev)
            
            # Échantillonner l'action
            dist = torch.distributions.Categorical(policy)
            action = dist.sample()
            
            # Exécuter l'action
            s_next, reward, terminated, truncated, _ = self.env.step(action.item())
            done = terminated or truncated
            s_next = torch.tensor(s_next, dtype=torch.float32).to(self.device)
            
            # Stocker les données pour l'entraînement
            states.append(s)
            policies.append(policy)
            values.append(value.squeeze())
            predictions.append(s_pred)
            actions_list.append(action)
            rewards_list.append(reward)
            
            s = s_next
            episode_reward += reward
            step += 1
        
        return states, policies, values, predictions, actions_list, rewards_list, episode_reward
    
    def update_model(self, states, policies, values, predictions, actions, rewards):
        """Met à jour le modèle avec les données collectées"""
        self.optimizer.zero_grad()
        
        # Convertir en tenseurs
        actions_tensor = torch.stack(actions)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        
        # Calculer les rewards actualisés
        discounted_rewards = self._discount_rewards(rewards_tensor)
        
        total_loss = 0
        loss_info = {}
        
        # Mise à jour pas à pas (ou on peut faire un batch)
        for i in range(len(states)):
            # Récupérer la prédiction correspondante au bon état
            if i < len(states) - 1:  # s_pred[i] prédit states[i+1]
                s_next = states[i + 1]
                s_pred = predictions[i]
                
                loss, step_info = self.compute_compound_loss(
                    policies[i], values[i], s_pred, s_next, 
                    actions_tensor[i], discounted_rewards[i]
                )
                total_loss += loss
                
                # Accumuler les informations de loss
                for key, value in step_info.items():
                    if key not in loss_info:
                        loss_info[key] = []
                    loss_info[key].append(value)
        
        # Moyenne des losses
        total_loss = total_loss / len(states)
        for key in loss_info:
            loss_info[key] = np.mean(loss_info[key])
        loss_info['total_loss'] = total_loss.item()
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return loss_info
    
    def _discount_rewards(self, rewards, gamma=0.99):
        """Calcule les rewards actualisés"""
        discounted = torch.zeros_like(rewards)
        running_add = 0
        for t in reversed(range(len(rewards))):
            running_add = running_add * gamma + rewards[t]
            discounted[t] = running_add
        return discounted
    
    def train(self, num_episodes=1000):
        """Boucle d'entraînement principale"""
        print("🎯 Début de l'entraînement NESM avec optimisation par erreur prédictive")
        
        for episode in range(num_episodes):
            # Collecter les données
            states, policies, values, predictions, actions, rewards, episode_reward = self.train_episode()
            
            # Mettre à jour le modèle
            loss_info = self.update_model(states, policies, values, predictions, actions, rewards)
            
            # Logging
            if episode % 50 == 0:
                print(f"📊 Episode {episode:4d} | "
                      f"Reward: {episode_reward:7.2f} | "
                      f"Total Loss: {loss_info['total_loss']:7.4f} | "
                      f"Pred Loss: {loss_info['prediction_loss']:7.4f} | "
                      f"Entropy: {loss_info['entropy']:7.4f}")

# Entraînement
if __name__ == "__main__":
    trainer = NESMTrainer()
    trainer.train(num_episodes=500)