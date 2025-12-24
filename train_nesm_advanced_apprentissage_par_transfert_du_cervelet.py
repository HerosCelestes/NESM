# erreur prédictive du cervelet Version avec apprentissage par transfert du cervelet (version avancée)
"""
1. Points clés de l'optimisation :
Loss composite : Combine policy loss + value loss + prediction loss
Guidance prédictive : Utilise l'erreur du cervelet pour modifier les rewards
Exploration intelligente : Ajuste l'exploration basée sur l'incertitude des prédictions
Optimiseurs séparés : Permet un apprentissage différencié des composantes

2. Avantages de cette approche :
Meilleure généralisation : Le modèle apprend les dynamiques de l'environnement
Exploration plus efficace : Basée sur l'incertitude des prédictions
Apprentissage plus stable : Signal de supervision additionnel
Transfert de connaissances : Le cervelet apprend un modèle interne de l'environnement
"""
# Version avec apprentissage par transfert du cervelet (CORRIGÉE)
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from nesm_core import NESM
from env_multimodal import MultimodalEnv

class AdvancedNESMTrainer:
    def __init__(self, state_dim=4, act_dim=3, hidden_dim=32):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NESM(state_dim, act_dim, hidden_dim).to(self.device)
        
        # Optimiseurs séparés pour différentes parties du modèle
        self.policy_optimizer = optim.Adam(
            list(self.model.basal.parameters()) + 
            list(self.model.cortex.parameters()) +
            list(self.model.thalamus.parameters()) +
            list(self.model.brainstem.parameters()) +
            list(self.model.spinal.parameters()), 
            lr=1e-3
        )
        
        self.cerebellum_optimizer = optim.Adam(
            self.model.cerebellum.parameters(), lr=1e-3
        )
        
        self.criteria = {
            'policy': nn.CrossEntropyLoss(),
            'value': nn.MSELoss(),
            'prediction': nn.MSELoss()
        }
        
        self.env = MultimodalEnv()
        self.hidden_dim = hidden_dim
    
    def train_with_predictive_guidance(self, num_episodes=1000):
        """
        Entraînement où l'erreur prédictive guide l'apprentissage des politiques
        """
        print("🚀 Démarrage de l'entraînement avancé NESM avec guidance prédictive")
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            s = torch.tensor(obs, dtype=torch.float32).to(self.device)
            h_prev = torch.zeros(1, self.hidden_dim).to(self.device)  # CORRECTION ICI
            
            episode_data = []
            episode_reward = 0
            done = False
            
            while not done:
                # Forward pass
                policy, value, s_pred, h_prev = self.model(s, h_prev)
                
                # Échantillonner avec exploration basée sur l'incertitude
                action = self._sample_with_uncertainty(policy, s_pred)
                
                # Environnement
                s_next, reward, terminated, truncated, _ = self.env.step(action.item())
                done = terminated or truncated
                s_next_tensor = torch.tensor(s_next, dtype=torch.float32).to(self.device)
                
                # Stocker
                episode_data.append({
                    'state': s.clone(),
                    'policy': policy,
                    'value': value,
                    'prediction': s_pred,
                    'action': action,
                    'reward': reward,
                    'next_state': s_next_tensor
                })
                
                s = s_next_tensor
                episode_reward += reward
            
            # Mise à jour avec guidance prédictive
            self._update_with_predictive_guidance(episode_data, episode, episode_reward)
    
    def _sample_with_uncertainty(self, policy, s_pred, exploration_weight=0.1):
        """
        Échantillonne les actions en considérant l'incertitude des prédictions
        """
        # Mesure d'incertitude basée sur la variance des prédictions
        prediction_uncertainty = torch.var(s_pred).item()
        
        # Ajuster l'exploration basée sur l'incertitude
        adjusted_policy = policy * (1 + exploration_weight * prediction_uncertainty)
        adjusted_policy = adjusted_policy / adjusted_policy.sum()
        
        dist = torch.distributions.Categorical(adjusted_policy)
        return dist.sample()
    
    def _update_with_predictive_guidance(self, episode_data, episode, episode_reward):
        """Mise à jour utilisant l'erreur prédictive comme signal de guidance"""
        
        if len(episode_data) < 2:
            return
        
        # 1. D'abord, mettre à jour le cervelet (prédiction)
        self.cerebellum_optimizer.zero_grad()
        cerebellum_loss = 0
        valid_predictions = 0
        
        for i, data in enumerate(episode_data[:-1]):
            # CORRECTION: S'assurer que les dimensions correspondent
            target_state = episode_data[i+1]['state']
            if data['prediction'].shape == target_state.shape:
                pred_loss = self.criteria['prediction'](data['prediction'], target_state)
                cerebellum_loss += pred_loss
                valid_predictions += 1
        
        if valid_predictions > 0:
            cerebellum_loss = cerebellum_loss / valid_predictions
            cerebellum_loss.backward()
            self.cerebellum_optimizer.step()
        
        # 2. Ensuite, mettre à jour la politique avec guidance prédictive
        self.policy_optimizer.zero_grad()
        
        policy_loss = 0
        value_loss = 0
        valid_updates = 0
        
        for i, data in enumerate(episode_data):
            try:
                # CORRECTION: S'assurer que tous les tenseurs sont float32
                predictive_bonus = -torch.mean((data['prediction'] - data['next_state'])**2).item()
                enhanced_reward = data['reward'] + 0.1 * predictive_bonus
                
                # CORRECTION: Convertir en float32 explicitement
                enhanced_reward_tensor = torch.tensor(enhanced_reward, dtype=torch.float32).to(self.device)
                
                # Loss standard
                advantage = enhanced_reward - data['value'].item()
                
                # CORRECTION: Vérifier les dimensions
                if data['policy'].shape[0] > 0 and data['action'].shape[0] > 0:
                    policy_loss += -torch.log(data['policy'][0, data['action']]) * advantage
                    
                    # CORRECTION: S'assurer que value a la bonne forme
                    value_target = enhanced_reward_tensor.unsqueeze(0) if data['value'].dim() == 2 else enhanced_reward_tensor
                    value_loss += self.criteria['value'](data['value'].squeeze(), value_target)
                    
                    valid_updates += 1
                    
            except Exception as e:
                print(f"⚠️ Erreur dans l'update à l'étape {i}: {e}")
                continue
        
        if valid_updates > 0:
            policy_loss = policy_loss / valid_updates
            value_loss = value_loss / valid_updates
            
            total_policy_loss = policy_loss + 0.5 * value_loss
            
            # CORRECTION: Vérifier que la loss est un tenseur valide
            if torch.is_tensor(total_policy_loss) and total_policy_loss.requires_grad:
                total_policy_loss.backward()
                
                # Gradient clipping pour la stabilité
                torch.nn.utils.clip_grad_norm_(self.policy_optimizer.param_groups[0]['params'], max_norm=1.0)
                
                self.policy_optimizer.step()
        
        if episode % 50 == 0:
            cerebellum_loss_val = cerebellum_loss.item() if valid_predictions > 0 else 0
            policy_loss_val = policy_loss.item() if valid_updates > 0 else 0
            
            print(f"🎯 Episode {episode} | "
                  f"Reward: {episode_reward:6.2f} | "
                  f"Cerebellum Loss: {cerebellum_loss_val:.4f} | "
                  f"Policy Loss: {policy_loss_val:.4f}")

# Utilisation
if __name__ == "__main__":
    advanced_trainer = AdvancedNESMTrainer()
    advanced_trainer.train_with_predictive_guidance(num_episodes=500)