"""
Points clés de cette version avancée :
Exploration intelligente : Basée sur l'incertitude des prédictions
Reward shaping : Bonus pour les bonnes prédictions
Optimiseurs séparés : Apprentissage différencié cervelet/politique
Tracking complet : Métriques détaillées et visualisation
Stabilisation : Gradient clipping et normalisation
"""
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
        
        # CORRECTION: Forcer le modèle en float32
        self.model = self.model.float()
        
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
        self.hidden_dim = hidden_dim  # CORRECTION: Stocker hidden_dim
        
        # Pour le tracking des performances
        self.episode_rewards = []
        self.prediction_errors = []
        self.policy_entropies = []
        
        print(f"✅ Modèle initialisé en float32 sur {self.device}")

    def _ensure_float32(self, tensor):
        """Garantit que le tenseur est en float32"""
        return tensor.float() if tensor.dtype != torch.float32 else tensor

    def _ensure_same_shape(self, pred, target):
        """Ajuste les shapes pour qu'elles correspondent"""
        if pred.dim() == 1 and target.dim() == 2:
            pred = pred.unsqueeze(0)
        elif pred.dim() == 2 and target.dim() == 1:
            target = target.unsqueeze(0)
        return pred, target

    def train_with_predictive_guidance(self, num_episodes=1000):
        """
        Entraînement où l'erreur prédictive guide l'apprentissage des politiques
        """
        print("🚀 Démarrage de l'entraînement avancé NESM avec guidance prédictive")
        print("=" * 70)
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            s = torch.tensor(obs, dtype=torch.float32).to(self.device)
            # CORRECTION: Utiliser self.hidden_dim et dtype explicit
            h_prev = torch.zeros(1, self.hidden_dim, dtype=torch.float32).to(self.device)
            
            episode_data = []
            episode_reward = 0
            total_prediction_error = 0
            total_entropy = 0
            step_count = 0
            
            done = False
            while not done and step_count < 200:  # Limite de pas par épisode
                # Forward pass
                policy, value, s_pred, h_prev = self.model(s, h_prev)
                
                # CORRECTION: S'assurer que tout est en float32
                policy = self._ensure_float32(policy)
                value = self._ensure_float32(value)
                s_pred = self._ensure_float32(s_pred)
                
                # Échantillonner avec exploration basée sur l'incertitude
                action = self._sample_with_predictive_uncertainty(policy, s_pred, step_count)
                
                # Environnement
                s_next, reward, terminated, truncated, _ = self.env.step(action.item())
                done = terminated or truncated
                s_next_tensor = torch.tensor(s_next, dtype=torch.float32).to(self.device)
                
                # CORRECTION: Ajuster les shapes avant calcul
                s_pred_adj, s_next_adj = self._ensure_same_shape(s_pred, s_next_tensor)
                
                # Calculer l'erreur de prédiction
                prediction_error = torch.mean((s_pred_adj - s_next_adj)**2).item()
                total_prediction_error += prediction_error
                
                # Calculer l'entropie de la politique
                dist = torch.distributions.Categorical(policy)
                entropy = dist.entropy().item()
                total_entropy += entropy
                
                # Stocker les données
                episode_data.append({
                    'state': s.clone(),
                    'policy': policy,
                    'value': value,
                    'prediction': s_pred,
                    'action': action,
                    'reward': reward,
                    'next_state': s_next_tensor,
                    'prediction_error': prediction_error
                })
                
                s = s_next_tensor
                episode_reward += reward
                step_count += 1
            
            # Mise à jour avec guidance prédictive
            if len(episode_data) >= 2:  # CORRECTION: Vérifier qu'on a assez de données
                update_info = self._update_with_predictive_guidance(episode_data, episode)
            else:
                update_info = {'cerebellum_loss': 0, 'policy_loss': 0, 'value_loss': 0}
            
            # Tracking des métriques
            self.episode_rewards.append(episode_reward)
            self.prediction_errors.append(total_prediction_error / step_count if step_count > 0 else 0)
            self.policy_entropies.append(total_entropy / step_count if step_count > 0 else 0)
            
            # Logging
            if episode % 20 == 0:  # CORRECTION: Log plus fréquent pour debug
                avg_reward = np.mean(self.episode_rewards[-20:]) if episode >= 20 else episode_reward
                avg_pred_error = np.mean(self.prediction_errors[-20:]) if episode >= 20 else total_prediction_error / step_count if step_count > 0 else 0
                
                print(f"🎯 Episode {episode:4d} | "
                      f"Reward: {episode_reward:7.2f} | "
                      f"Avg Reward: {avg_reward:7.2f} | "
                      f"Pred Error: {avg_pred_error:7.4f} | "
                      f"Steps: {step_count:3d}")
    
    def _sample_with_predictive_uncertainty(self, policy, s_pred, step, 
                                          exploration_decay=0.995, base_epsilon=0.1):
        """
        Échantillonne les actions en considérant l'incertitude des prédictions
        et avec un epsilon qui décroit
        """
        # Décroissance de l'exploration
        epsilon = base_epsilon * (exploration_decay ** step)
        
        # Exploration epsilon-greedy améliorée
        if torch.rand(1).item() < epsilon:
            # Exploration: choisir une action au hasard
            return torch.randint(0, policy.shape[-1], (1,)).to(self.device)
        else:
            # Exploitation: considérer l'incertitude des prédictions
            pred_uncertainty = torch.var(s_pred).item()
            
            # Ajuster les probabilités basé sur l'incertitude
            uncertainty_bonus = 0.1 * pred_uncertainty
            adjusted_policy = policy * (1 + uncertainty_bonus)
            adjusted_policy = adjusted_policy / adjusted_policy.sum()
            
            dist = torch.distributions.Categorical(adjusted_policy)
            return dist.sample()
    
    def _update_with_predictive_guidance(self, episode_data, episode):
        """Mise à jour utilisant l'erreur prédictive comme signal de guidance"""
        
        # CORRECTION: Convertir tous les tenseurs en float32
        for data in episode_data:
            data['state'] = self._ensure_float32(data['state'])
            data['policy'] = self._ensure_float32(data['policy'])
            data['value'] = self._ensure_float32(data['value'])
            data['prediction'] = self._ensure_float32(data['prediction'])
            data['next_state'] = self._ensure_float32(data['next_state'])
        
        # 1. D'abord, mettre à jour le cervelet (apprentissage du modèle interne)
        self.cerebellum_optimizer.zero_grad()
        cerebellum_loss = 0
        valid_predictions = 0
        
        for i, data in enumerate(episode_data[:-1]):
            # CORRECTION: Ajuster les shapes avant calcul
            prediction = data['prediction']
            target_state = episode_data[i+1]['state']
            prediction, target_state = self._ensure_same_shape(prediction, target_state)
            
            # Le cervelet apprend à prédire le prochain état
            if prediction.shape == target_state.shape:
                pred_loss = self.criteria['prediction'](prediction, target_state)
                cerebellum_loss += pred_loss
                valid_predictions += 1
        
        # Normaliser la loss seulement si on a des prédictions valides
        if valid_predictions > 0:
            cerebellum_loss = cerebellum_loss / valid_predictions
            cerebellum_loss.backward()
            self.cerebellum_optimizer.step()
        
        # 2. Ensuite, mettre à jour la politique avec guidance prédictive
        self.policy_optimizer.zero_grad()
        
        # CORRECTION: Initialiser comme des tenseurs avec requires_grad
        policy_loss = torch.tensor(0.0, dtype=torch.float32, device=self.device, requires_grad=True)
        value_loss = torch.tensor(0.0, dtype=torch.float32, device=self.device, requires_grad=True)
        total_advantage = 0
        valid_updates = 0
        
        # Calculer les rewards actualisés
        rewards = torch.tensor([data['reward'] for data in episode_data], 
                              dtype=torch.float32).to(self.device)
        discounted_rewards = self._compute_discounted_rewards(rewards)
        
        for i, data in enumerate(episode_data):
            try:
                # Reward modifié basé sur la qualité des prédictions
                predictive_accuracy = 1.0 / (1.0 + data['prediction_error'])
                enhanced_reward = data['reward'] + 0.2 * predictive_accuracy
                
                # CORRECTION: Convertir en tensor float32
                enhanced_reward_tensor = torch.tensor(enhanced_reward, dtype=torch.float32, device=self.device)
                
                # Advantage calculé avec les rewards améliorés
                advantage = discounted_rewards[i] - data['value'].item()
                total_advantage += advantage
                
                # CORRECTION: Calcul sécurisé de la policy loss
                action_idx = data['action'].item() if data['action'].numel() == 1 else data['action'][0]
                log_prob = torch.log(data['policy'][0, action_idx] + 1e-8)  # Éviter log(0)
                policy_loss = policy_loss + (-log_prob * advantage)
                
                # CORRECTION: Ajuster les dimensions pour value loss
                value_pred = data['value'].squeeze()
                if value_pred.dim() == 0:
                    value_pred = value_pred.unsqueeze(0)
                
                value_loss = value_loss + self.criteria['value'](value_pred, enhanced_reward_tensor)
                
                valid_updates += 1
                
            except Exception as e:
                print(f"⚠️ Erreur dans l'update à l'étape {i}: {e}")
                continue
        
        # CORRECTION: Normaliser seulement si on a des updates valides
        if valid_updates > 0:
            policy_loss = policy_loss / valid_updates
            value_loss = value_loss / valid_updates
            
            # Loss totale pour la politique
            total_policy_loss = policy_loss + 0.5 * value_loss
            
            # CORRECTION: Vérifier que la loss est finie avant backward
            if torch.isfinite(total_policy_loss).all():
                total_policy_loss.backward()
                
                # Gradient clipping pour la stabilité
                torch.nn.utils.clip_grad_norm_(self.policy_optimizer.param_groups[0]['params'], max_norm=1.0)
                
                self.policy_optimizer.step()
        
        return {
            'cerebellum_loss': cerebellum_loss.item() if valid_predictions > 0 else 0,
            'policy_loss': policy_loss.item() if valid_updates > 0 else 0,
            'value_loss': value_loss.item() if valid_updates > 0 else 0,
            'advantage': total_advantage / len(episode_data) if episode_data else 0
        }
    
    def _compute_discounted_rewards(self, rewards, gamma=0.99):
        """Calcule les rewards actualisés avec discount factor"""
        discounted = torch.zeros_like(rewards)
        running_add = 0
        for t in reversed(range(len(rewards))):
            running_add = running_add * gamma + rewards[t]
            discounted[t] = running_add
        
        # Normaliser les rewards pour stabiliser l'entraînement
        if len(discounted) > 1:
            discounted = (discounted - discounted.mean()) / (discounted.std() + 1e-8)
        
        return discounted
    
    def plot_training_progress(self):
        """Visualise la progression de l'entraînement"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.7)
        axes[0, 0].set_title('Reward par épisode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Rewards moyennes (fenêtre glissante)
        window = 50
        if len(self.episode_rewards) >= window:
            moving_avg = [np.mean(self.episode_rewards[i-window:i]) 
                         for i in range(window, len(self.episode_rewards))]
            axes[0, 1].plot(range(window, len(self.episode_rewards)), moving_avg, 'r-', linewidth=2)
        axes[0, 1].set_title(f'Reward moyenne ({window} épisodes)')
        axes[0, 1].set_ylabel('Reward moyenne')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Erreur de prédiction
        axes[1, 0].plot(self.prediction_errors, alpha=0.7, color='orange')
        axes[1, 0].set_title('Erreur de prédiction du cervelet')
        axes[1, 0].set_ylabel('Erreur MSE')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Entropie de la politique
        axes[1, 1].plot(self.policy_entropies, alpha=0.7, color='green')
        axes[1, 1].set_title('Entropie de la politique')
        axes[1, 1].set_ylabel('Entropie')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# Entraînement principal
if __name__ == "__main__":
    # Paramètres
    state_dim = 4
    act_dim = 3
    hidden_dim = 32
    num_episodes = 500
    
    # Lancement de l'entraînement
    advanced_trainer = AdvancedNESMTrainer(state_dim, act_dim, hidden_dim)
    
    try:
        advanced_trainer.train_with_predictive_guidance(num_episodes=num_episodes)
        
        # Visualisation des résultats
        print("\n📈 Entraînement terminé! Affichage des résultats...")
        advanced_trainer.plot_training_progress()
        
    except KeyboardInterrupt:
        print("\n⏹️ Entraînement interrompu par l'utilisateur")
        advanced_trainer.plot_training_progress()
    
    except Exception as e:
        print(f"\n❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()