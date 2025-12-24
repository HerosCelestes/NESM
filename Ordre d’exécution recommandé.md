# 🧩 Plan d’exécution complet du projet NESM

## Objectif général

Ce pipeline vise à simuler, entraîner, diagnostiquer et analyser le modèle Neuro-Evolutionary System Model (NESM) dans un environnement expérimental unifié sous Ubuntu 24 + JupyterHub + PyTorch + CUDA (Tesla V100).

Il suit une logique inspirée des workflows MLOps : initialisation → exécution → validation → diagnostic → export scientifique.

---

## 1. Pré-requis système et environnement**
###  1.1. Configuration requise

| Composant  | Configuration minimale | Configuration optimale        |
| ---------- | ---------------------- | ----------------------------- |
| CPU        | 8 cœurs                | 20 cœurs (HPE ML350 Gen10)    |
| RAM        | 32 Go                  | 96 Go                         |
| GPU        | optionnel              | NVIDIA Tesla V100 32 Go       |
| OS         | Ubuntu 24.04 LTS       | Ubuntu Server 24.04 + CUDA 12 |
| Python     | ≥ 3.10                 | 3.12                          |
| PyTorch    | ≥ 2.3                  | 2.5 + CUDA 12                 |
| JupyterLab | ≥ 4.0                  | intégré à JupyterHub          |

---

### 1.2. Installation

```bash
cd ~/nesm
pip install torch torchvision gym numpy matplotlib seaborn pyyaml ipywidgets pandas gymnasium
jupyter nbextension enable --py widgetsnbextension
```
# sudo /opt/jupyterhub/bin/python3 -m pip install gym==0.26.2
# sudo /opt/jupyterhub/bin/python3 -m pip install gymnasium

---

## 2. Structure du répertoire de travail

```
nesm/
├── env_multimodal.py        # environnement sensoriel synthétique (gym-like)
├── nesm_core.py             # architecture biologique NESM (PyTorch)
├── train_nesm.py            # boucle d’entraînement (A2C/PPO minimal)
├── test_nesm.py             # validation unitaire et intégration
├── configs/
│   └── nesm_default.yaml    # configuration par défaut et hyperparamètres
├── NESM_Diagnostics.ipynb   # notebook interactif de visualisation et d’analyse
└── runs/
    └── nesm_diagnostics/    # résultats, métriques et graphiques exportés
```

---

## 3. Ordre d’exécution recommandé

### Étape 1 : Initialisation de l’environnement

Fichier : `env_multimodal.py` dans l'environnement /home/herosceleste/NEMS

```bash
python env_multimodal.py
```

>  Vérifie que l’environnement multimodal (vision, toucher, proprioception, audition) se génère sans erreur.
> Sortie : observation aléatoire et espace d’actions `Discrete(3)`.

---

### Étape 2 : Chargement de l’architecture

Fichier : `nesm_core.py`

> Charge les modules biologiques : *ThalamusGate*, *Cortex*, *Cerebellum*, *Basal Ganglia*, *Brainstem*, *SpinalCord*.
> Vérifie que la classe `NESM` se compile correctement avec PyTorch :

```python
from nesm_core import NESM
model = NESM(state_dim=4, act_dim=3, hidden_dim=64)
print(model)
```

---

### Étape 3 : Entraînement de base

Fichier : `train_nesm.py`

```bash
python train_nesm.py
```

> Lance la boucle PPO minimaliste pour 100 épisodes (ou selon `configs/nesm_default.yaml`).
> Sauvegarde automatique des récompenses et métriques dans la mémoire vive.
> Sortie console : évolution de la récompense et de l’énergie à chaque épisode.

---

### Étape 4 : Validation unitaire et intégration

Fichier : `test_nesm.py`

```bash
python test_nesm.py
```

>  Vérifie chaque composant individuellement, puis le flux complet.
> Produit trois graphiques :
>
> * Récompense cumulée
> * *Énergie moyenne (Brainstem)
> * **Erreur prédictive (Cerebellum)**
>
> Sortie attendue : ` Tous les modules NESM ont été validés avec succès.`

---

### Étape 5 : Diagnostic interactif et visualisation

**Notebook :** `NESM_Diagnostics.ipynb`

> Lancement dans JupyterLab :

```ouvrir et le réaliser dans l'environnement Jupyter
NESM_Diagnostics.ipynb
# jupyter-lab NESM_Diagnostics.ipynb
```

Fonctions clés :

* réglage en temps réel de `lr`, `γ`, `λ_pred`, `λ_pol`, `λ_ene` ;
* courbes dynamiques (récompense, énergie, erreur prédictive) ;
* export automatique des métriques :

   `runs/nesm_diagnostics/metrics.csv`
   `runs/nesm_diagnostics/metrics_plot.png`
* affichage de :

  statistiques : moyenne, écart-type, min/max ;
  corrélations inter-variables (heatmap Seaborn).

---

### Étape 6 : Analyse et export scientifique

Dans le notebook : dernière cellule

> Génère automatiquement le rapport analytique :

```bash
runs/nesm_diagnostics/metrics.csv
runs/nesm_diagnostics/metrics_plot.png
```
---

## 4. Workflow visuel (pipeline)

```
[env_multimodal] ──► [nesm_core] ──► [train_nesm]
       │                     │              │
       ▼                     ▼              ▼
   Environnement        Architecture     Entraînement
       │                                     │
       ├────────► [test_nesm] ───────────────┤
       │                                     │
       ▼                                     ▼
 [NESM_Diagnostics.ipynb] ──► Export CSV/PNG/PDF
```

---

## 5. Vérification finale et intégration Spark

> Pour collecter les résultats via Apache Spark (optionnel) :

```python
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("NESM_Metrics").getOrCreate()
df = spark.read.csv("runs/nesm_diagnostics/metrics.csv", header=True, inferSchema=True)
df.describe().show()
```

> Permet de visualiser les tendances NESM directement dans ton DataLake Silver/HDFS.

---

## 6. Extensions futures

| Extension                        | Description                                        | Fichier cible  |
| -------------------------------- | -------------------------------------------------- | -------------- |
|    `nesm_replay.py`              | Relecture et visualisation d’épisodes enregistrés  | à créer        |
|    `nesm_ablation.ipynb`         | Études d’ablation des modules biologiques          | à créer        |
|    `nesm_spark_etl.py`           | Pipeline Spark pour agrégation multi-expériences   | à créer        |
|    `NESM_Report_Generator.ipynb` | Génération automatique du rapport PDF scientifique | en préparation |

---

## Résumé du flux d’exécution

| Étape | Fichier                  | Type      | Objectif                                   | Sortie principale          |
| ----- | ------------------------ | --------- | ------------------------------------------ | -------------------------- |
| 1     | `env_multimodal.py`      | .py       | Crée l’environnement sensoriel synthétique | états et récompenses       |
| 2     | `nesm_core.py`           | .py       | Définit l’architecture bio-inspirée NESM   | modèle PyTorch             |
| 3     | `train_nesm.py`          | .py       | Entraîne le modèle (PPO minimal)           | log console                |
| 4     | `test_nesm.py`           | .py       | Vérifie la cohérence des modules           | 3 graphiques + validations |
| 5     | `NESM_Diagnostics.ipynb` | .ipynb    | Diagnostic, analyse, corrélation           | CSV + PNG                  |
| 6     | (Optionnel)              | Spark ETL | Agrégation des expériences                 | tableau Silver             |

---
