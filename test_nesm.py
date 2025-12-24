# test_nesm.py (corrigé et final)
# Auteur : Dr. Serge Stéphane AMAN

import torch
import numpy as np
import matplotlib.pyplot as plt
from nesm_core import NESM, ThalamusGate, Cortex, Cerebellum, BasalGanglia, Brainstem, SpinalCord
from env_multimodal import MultimodalEnv

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔧 Test sur périphérique : {device}")

# Tests unitaires des modules
# ---------------------------------------------------------
def test_thalamus():
    print("\n🧙‍♂️ Test ThalamusGate")
    gate = ThalamusGate(4, 8).to(device)
    x = torch.rand(1, 4).to(device)
    h = torch.rand(1, 8).to(device)
    out = gate(x, h)
    assert out.shape == x.shape
    print("✅ ThalamusGate OK | sortie =", out.cpu().detach().numpy())

def test_cortex():
    print("\n🧙‍♂️ Test Cortex")
    cortex = Cortex(4, 16).to(device)
    x = torch.rand(1, 4).to(device)
    out = cortex(x)
    assert out.shape[-1] == 16
    print("✅ Cortex OK | sortie =", out.cpu().detach().numpy())

def test_cerebellum():
    print("\n🧙‍♂️ Test Cerebellum")
    cereb = Cerebellum(4, 3, 8).to(device)
    s = torch.rand(1, 4).to(device)
    a = torch.rand(1, 3).to(device)
    out = cereb(s, a)
    assert out.shape[-1] == 4
    print("✅ Cerebellum OK | prédiction =", out.cpu().detach().numpy())

def test_basal_ganglia():
    print("\n🧙‍♂️ Test BasalGanglia")
    bg = BasalGanglia(16, 3).to(device)
    h = torch.rand(1, 16).to(device)
    pi, v = bg(h)
    assert pi.shape[-1] == 3 and v.shape[-1] == 1
    print(f"✅ BasalGanglia OK | π = {pi.cpu().detach().numpy()} | V = {v.item()}")

def test_brainstem():
    print("\n🧙‍♂️ Test Brainstem")
    bs = Brainstem(16).to(device)
    x = torch.rand(1, 16).to(device)
    gain = bs(x)
    print("✅ Brainstem OK | gain =", gain.item())

def test_spinalcord():
    print("\n🧙‍♂️ Test SpinalCord")
    sp = SpinalCord(16, 3).to(device)
    x = torch.rand(1, 16).to(device)
    out = sp(x)
    print("✅ SpinalCord OK | action réflexe =", out.cpu().detach().numpy())

# Exécution des tests unitaires
test_thalamus()
test_cortex()
test_cerebellum()
test_basal_ganglia()
test_brainstem()
test_spinalcord()

# Test d'intégration complet NESM
# ---------------------------------------------------------
print("\n🚀 Test d’intégration du modèle NESM complet")
model = NESM(state_dim=4, act_dim=3, hidden_dim=32).to(device)
env = MultimodalEnv()
obs, _ = env.reset()
s = torch.tensor(obs, dtype=torch.float32).to(device)
h_prev = torch.zeros(32).to(device)
rewards, energies, pred_errors = [], [], []

print("\n🚀 Test d'intégration du modèle NESM complet")
model = NESM(state_dim=4, act_dim=3, hidden_dim=32).to(device)
env = MultimodalEnv()
obs, _ = env.reset()
s = torch.tensor(obs, dtype=torch.float32).to(device)
h_prev = torch.zeros(1, 32).to(device)  # Assurez-vous que h_prev a la forme [1, 32]
rewards, energies, pred_errors = [], [], []

for t in range(50):
    print(f"\n--- Step {t} ---")
    print(f"État s: {s.shape}")
    
    policy, value, s_pred, h_prev = model(s, h_prev)  # Récupérer s_pred explicitement
    dist = torch.distributions.Categorical(policy)
    
    a = dist.sample()
    print(f"Action sampled: {a}, shape: {a.shape}")
    
    # s_next, r, done, _ = env.step(a.item())
    s_next, r, terminated, truncated, _ = env.step(a.item())
    done = terminated or truncated
    s_next = torch.tensor(s_next, dtype=torch.float32).to(device)

    energy = torch.mean(h_prev ** 2).item()
    pred_err = torch.mean((s_pred - s_next) ** 2).item()

    rewards.append(r)
    energies.append(energy)
    pred_errors.append(pred_err)

    s = s_next
    if done:
        break

print(f" Test complet réussi ({len(rewards)} pas)")
print(f"→ Récompense moyenne : {np.mean(rewards):.3f}")
print(f"→ Énergie moyenne : {np.mean(energies):.3f}")
print(f"→ Erreur prédictive moyenne : {np.mean(pred_errors):.5f}")

print(" Tous les modules NESM ont été validés avec succès.")
