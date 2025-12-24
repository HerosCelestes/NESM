# NESM Core Architecture – PyTorch
# Auteur : Dr. Serge Stéphane AMAN
# =================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# Modules biologiques simulés
class ThalamusGate(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, in_dim)

    def forward(self, x, h_prev):
        gate = torch.sigmoid(self.fc(h_prev))
        return gate * x


class Cerebellum(nn.Module):
    """Prédiction sensorimotrice"""
    def __init__(self, in_dim, act_dim, hidden_dim):
        super().__init__()
        self.in_dim = in_dim
        self.act_dim = act_dim
        self.lstm = nn.LSTM(in_dim + act_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, in_dim)

    def forward(self, s, a):
        # Debug: afficher les dimensions pour diagnostic
        print(f"🔍 Cerebellum - s: {s.shape}, a: {a.shape}")
        
        # S'assurer que les tenseurs ont au moins 2 dimensions [batch, features]
        if s.dim() == 1:
            s = s.unsqueeze(0)  # [4] -> [1, 4]
        if a.dim() == 1:
            a = a.unsqueeze(0)  # [3] -> [1, 3]
        
        # Concaténer selon la dernière dimension
        x = torch.cat([s, a], dim=-1)
        print(f"🔍 Après concat - x: {x.shape}")
        
        # Ajouter la dimension de séquence pour LSTM [batch, seq_len, features]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [1, 7] -> [1, 1, 7]
        
        print(f"🔍 Avant LSTM - x: {x.shape}")
        h, _ = self.lstm(x)
        print(f"🔍 Après LSTM - h: {h.shape}")
        output = self.fc(h.squeeze(1))
        print(f"🔍 Sortie Cerebellum: {output.shape}")
        return output


class BasalGanglia(nn.Module):
    """Sélection d'action (acteur-critique)"""
    def __init__(self, in_dim, act_dim):
        super().__init__()
        self.policy = nn.Linear(in_dim, act_dim)
        self.value = nn.Linear(in_dim, 1)

    def forward(self, h):
        logits = self.policy(h)
        value = self.value(h)
        return torch.softmax(logits, dim=-1), value


class Brainstem(nn.Module):
    """Régulation énergétique"""
    def __init__(self, in_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, 1)

    def forward(self, x):
        energy = torch.mean(x**2, dim=-1, keepdim=True)
        gain = torch.clamp(0.8 + 0.2 * energy, 0.8, 1.2)
        return gain


class SpinalCord(nn.Module):
    """Réflexe moteur rapide"""
    def __init__(self, in_dim, act_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, act_dim)

    def forward(self, x):
        return torch.tanh(self.fc(x))


class Cortex(nn.Module):
    """Empilement de couches convolutionnelles + MLP"""
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=in_dim, out_channels=16, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(32, hidden_dim)

    def forward(self, x):
        # reshape [B, F] → [B, F, 1] pour avoir F comme canaux
        x = x.unsqueeze(-1)
        z = self.conv(x).squeeze(-1)  # devient [B, 32]
        return torch.tanh(self.fc(z))


class NESM(nn.Module):
    def __init__(self, state_dim, act_dim, hidden_dim=64):
        super().__init__()
        self.thalamus = ThalamusGate(state_dim, hidden_dim)
        self.cortex = Cortex(state_dim, hidden_dim)
        self.basal = BasalGanglia(hidden_dim, act_dim)
        self.cerebellum = Cerebellum(state_dim, act_dim, hidden_dim)
        self.brainstem = Brainstem(hidden_dim)
        self.spinal = SpinalCord(hidden_dim, act_dim)

    def forward(self, s, h_prev):
        # S'assurer que s a la bonne dimension
        if s.dim() == 1:
            s = s.unsqueeze(0)
        
        x = self.thalamus(s, h_prev)
        h = self.cortex(x)
        gain = self.brainstem(h)
        h = gain * h
        policy, value = self.basal(h)
        a_reflex = self.spinal(h)  # action réflexe
        
        # Pour la prédiction cerebellum, on utilise une action one-hot basée sur la politique
        a_onehot = torch.nn.functional.one_hot(
            torch.argmax(policy, dim=-1), 
            num_classes=policy.shape[-1]
        ).float()
        
        print(f"🔍 NESM forward - s: {s.shape}, a_onehot: {a_onehot.shape}")
        s_pred = self.cerebellum(s, a_onehot)
        return policy, value, s_pred, h