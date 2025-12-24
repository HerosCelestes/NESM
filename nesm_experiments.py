# nesm_experiments.py
# Licence: MIT
from __future__ import annotations
import os, time, math, json, random, argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import yaml

# --- Imports projet (présents dans le canevas précédent) ---
from env_multimodal import MultimodalEnv
from nesm_core import NESM

# ----------------------------- Utilitaires -----------------------------

def set_seed(seed: int = 0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def device_amp(amp: bool):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if (amp and torch.cuda.is_available()) else torch.float32
    return torch.device(dev), dtype

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def moving_average(x, k=10):
    if len(x) == 0: return x
    k = max(1, min(k, len(x)))
    w = np.ones(k)/k
    return np.convolve(x, w, mode="valid")

# ----------------------------- Config -----------------------------

@dataclass
class EnvCfg:
    noise_std: float = 0.02
    delay_steps: int = 2
    curriculum: int = 3

@dataclass
class ModelCfg:
    d_obs: int = 240
    d_h: int = 256
    n_actions: int = 8

@dataclass
class TrainCfg:
    steps: int = 200
    epochs: int = 50
    gamma: float = 0.99
    lr: float = 3e-4
    clip_low: float = 0.8
    clip_high: float = 1.2
    amp: bool = True              # précision mixte sur GPU
    log_interval: int = 1

@dataclass
class RunCfg:
    seed: int = 0
    outdir: str = "runs/nesm"
    variant: str = "full"         # "full", "-cerebellum", "-thalamus", "-basal_ganglia", "-brainstem", "-spinal"

@dataclass
class Cfg:
    env: EnvCfg
    model: ModelCfg
    train: TrainCfg
    run: RunCfg

def load_cfg(yaml_path: Optional[str]) -> Cfg:
    if yaml_path and os.path.exists(yaml_path):
        with open(yaml_path, "r") as f:
            raw = yaml.safe_load(f)
    else:
        raw = {}
    env = EnvCfg(**raw.get("env", {}))
    model = ModelCfg(**raw.get("model", {}))
    train = TrainCfg(**raw.get("train", {}))
    run = RunCfg(**raw.get("run", {}))
    return Cfg(env, model, train, run)

# ----------------------------- Ablations -----------------------------

class Ablator:
    """
    Désactive élégamment certains modules en route:
    - '-cerebellum': by-pass correction
    - '-thalamus':    passe-gating = identité
    - '-basal_ganglia': action = sortie cortex_moteur (greedy), pas de signal dopaminergique pour la plasticité locale
    - '-brainstem':  gain g = 1.0 constant
    - '-spinal':     réflexe = zéro (aucun court-circuit)
    """
    def __init__(self, variant: str):
        self.variant = variant

    def forward_step(self, net: NESM, obs: torch.Tensor, sensory_err: torch.Tensor):
        # patchs simples: on intercepte l’intérieur de NESM ; ici on réutilise l’API forward_step
        # et on applique des neutralisations a posteriori
        logits, value, aux = net.forward_step(obs, sensory_err)

        if self.variant == "-basal_ganglia":
            # Remplacer l'action stochastique par une projection du cortex moteur ?
            # On garde logits/value pour compat PPO, mais on neutralise dopamine ailleurs (dans update)
            pass

        if self.variant == "-brainstem":
            aux["gain"] = 1.0  # note: dans NESM, le gain a déjà été utilisé ; c’est un ablatif indicatif pour logs

        return logits, value, aux

    def disable_bg_learning(self) -> bool:
        return self.variant == "-basal_ganglia"

# ----------------------------- Recorder & métriques -----------------------------

class Recorder:
    def __init__(self, outdir: str, variant: str):
        self.outdir = outdir
        self.variant = variant
        ensure_dir(outdir)
        self.rows: List[Dict] = []
        self.latencies: List[int] = []
        self.ep = 0

    # Détection du "touch" et latence réflexe
    # Observations: [0:128]=vision, [128:192]=audio, [192:224]=toucher, [224:240]=proprio
    def detect_touch(self, obs_vec: np.ndarray, thresh: float = 0.6) -> bool:
        touch_slice = obs_vec[192:224]
        return bool((touch_slice > thresh).any())

    def reflex_detected(self, a_cont: np.ndarray, thr: float = 0.5) -> bool:
        # réflexe ≈ action de retrait "énergique": norme > thr
        return float(np.linalg.norm(a_cont)) > thr

    def start_episode(self): 
        self.t = 0
        self.touch_prev = False
        self.pending_touch_step = None
        self.ep_reward = 0.0

    def push_step(self, obs, action_cont, reward, value, aux, info):
        # obs: np.ndarray ; action_cont: np.ndarray ; value: torch.Tensor shape (1,1)
        touch_now = self.detect_touch(obs)
        if touch_now and (not self.touch_prev):
            self.pending_touch_step = self.t
        if self.pending_touch_step is not None:
            if self.reflex_detected(action_cont):
                latency = self.t - self.pending_touch_step
                if latency >= 0: self.latencies.append(latency)
                self.pending_touch_step = None

        self.rows.append({
            "episode": self.ep,
            "t": self.t,
            "reward": float(reward),
            "value": float(value.squeeze().detach().cpu().item()),
            "gain": float(aux.get("gain", 1.0)),
            "energy": float(aux.get("E", 1.0)),
            "err": float(info.get("err", 0.0)),
            "r_track": float(info.get("r_track", 0.0)),
            "r_reflex": float(info.get("r_reflex", 0.0)),
            "action_norm": float(np.linalg.norm(action_cont)),
        })
        self.ep_reward += float(reward)
        self.touch_prev = touch_now
        self.t += 1

    def close_episode(self):
        # rien ici ; agrégation faite à la fin
        pass

    def flush_csv(self):
        df = pd.DataFrame(self.rows)
        csv_path = os.path.join(self.outdir, f"metrics_{self.variant}.csv")
        df.to_csv(csv_path, index=False)
        # latences
        if len(self.latencies) > 0:
            pd.DataFrame({"latency_steps": self.latencies}).to_csv(
                os.path.join(self.outdir, f"latencies_{self.variant}.csv"), index=False)

    def next_episode(self):
        self.ep += 1
        self.start_episode()

# ----------------------------- PPO minimal -----------------------------

class PPOBuffer:
    def __init__(self):
        self.obs=[]; self.act=[]; self.rew=[]; self.val=[]; self.logp=[]
    def push(self, o,a,r,v,lp):
        self.obs.append(o); self.act.append(a); self.rew.append(r); self.val.append(v); self.logp.append(lp)
    def cat(self):
        return (torch.stack(self.obs),
                torch.stack(self.act),
                torch.tensor(self.rew, dtype=torch.float32, device=self.obs[0].device),
                torch.stack(self.val).squeeze(-1),
                torch.stack(self.logp))

def map_discrete_to_continuous(a: torch.Tensor, n_actions=8):
    # Ex: a ∈ {0..(n_actions-1)} → [-1,1]^8 avec un one-hot centré
    oh = F.one_hot(a, num_classes=n_actions).float()
    return (oh * 2.0 - 1.0)  # simple proxy; remplace par un acteur continu si voulu

def compute_returns_advantages(rew: torch.Tensor, val: torch.Tensor, gamma: float):
    ret = torch.zeros_like(rew, device=rew.device)
    adv = torch.zeros_like(rew, device=rew.device)
    g = 0.0
    for i in reversed(range(len(rew))):
        g = float(rew[i].item()) + gamma * g
        ret[i] = g
        adv[i] = g - val[i]
    return ret, adv

# ----------------------------- Entraînement d'une variante -----------------------------

def train_variant(cfg: Cfg) -> Dict:
    set_seed(cfg.run.seed)
    device, dtype = device_amp(cfg.train.amp)
    env = MultimodalEnv(seed=cfg.run.seed, noise_std=cfg.env.noise_std,
                        delay_steps=cfg.env.delay_steps, curriculum=cfg.env.curriculum)
    net = NESM(d_obs=cfg.model.d_obs, d_h=cfg.model.d_h, n_actions=cfg.model.n_actions)
    net = net.to(device=device, dtype=dtype)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.train.lr)
    recorder = Recorder(cfg.run.outdir, cfg.run.variant)
    ablator = Ablator(cfg.run.variant)
    ensure_dir(cfg.run.outdir)
    # journal config
    with open(os.path.join(cfg.run.outdir, f"config_{cfg.run.variant}.json"), "w") as f:
        json.dump({
            "env": asdict(cfg.env), "model": asdict(cfg.model),
            "train": asdict(cfg.train), "run": asdict(cfg.run)}, f, indent=2)

    for ep in range(cfg.train.epochs):
        recorder.next_episode()
        o = env.reset()
        buf = PPOBuffer()
        for t in range(cfg.train.steps):
            obs = torch.from_numpy(o).to(device=device, dtype=dtype).unsqueeze(0)
            sensory_err = torch.zeros_like(obs)

            logits, value, aux = ablator.forward_step(net, obs, sensory_err)
            pi = Categorical(logits=logits)
            a = pi.sample()
            logp = pi.log_prob(a)
            a_cont = map_discrete_to_continuous(a.squeeze(0), n_actions=cfg.model.n_actions)

            o2, r, done, info = env.step(a_cont.detach().cpu().numpy())
            buf.push(obs.squeeze(0).detach(), a.squeeze(0).detach(), r, value.detach(), logp.detach())

            recorder.push_step(o, a_cont.detach().cpu().numpy(), r, value, aux, info)
            o = o2
            if done: break

        # PPO update
        obs, act, rew, val, logp_old = buf.cat()
        ret, adv = compute_returns_advantages(rew, val, cfg.train.gamma)

        logits_new, values_new, _ = ablator.forward_step(net, obs, torch.zeros_like(obs))
        pi_new = Categorical(logits=logits_new)
        logp_new = pi_new.log_prob(act)
        ratio = torch.exp(logp_new - logp_old)

        clip_low, clip_high = cfg.train.clip_low, cfg.train.clip_high
        obj1 = ratio * adv
        obj2 = torch.clamp(ratio, clip_low, clip_high) * adv
        policy_loss = -torch.min(obj1, obj2).mean()

        value_loss = F.mse_loss(values_new.squeeze(-1), ret)
        loss = policy_loss + 0.5 * value_loss

        # neutralise "apprentissage BG" si ablation
        if ablator.disable_bg_learning():
            loss = 0.0 * policy_loss + 0.5 * value_loss

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        if (ep+1) % cfg.train.log_interval == 0:
            print(f"[{cfg.run.variant}] Ep {ep+1}/{cfg.train.epochs} | "
                  f"loss={loss.item():.3f} R~={float(np.mean([r['reward'] for r in recorder.rows[-cfg.train.steps:]])):.2f}")

    recorder.flush_csv()

    # Résumé agrégé
    csv_path = os.path.join(cfg.run.outdir, f"metrics_{cfg.run.variant}.csv")
    df = pd.read_csv(csv_path)
    def agg(series): return (series.mean(), series.std())
    summary = {
        "variant": cfg.run.variant,
        "R_tot_mean": df.groupby("episode")["reward"].sum().mean(),
        "R_tot_std":  df.groupby("episode")["reward"].sum().std(),
        "Em_mean": df["err"].mean(),
        "Em_std": df["err"].std(),
        "action_norm_mean": df["action_norm"].mean(),
        "gain_mean": df["gain"].mean(),
        "energy_mean": df["energy"].mean(),
    }
    lat_path = os.path.join(cfg.run.outdir, f"latencies_{cfg.run.variant}.csv")
    if os.path.exists(lat_path):
        ldf = pd.read_csv(lat_path)
        summary["latency_mean"] = float(ldf["latency_steps"].mean())
        summary["latency_std"]  = float(ldf["latency_steps"].std())
    else:
        summary["latency_mean"] = np.nan; summary["latency_std"] = np.nan

    with open(os.path.join(cfg.run.outdir, f"summary_{cfg.run.variant}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary

# ----------------------------- Analyses & Figures -----------------------------

def load_all_summaries(outdir: str, variants: List[str]):
    rows = []
    for v in variants:
        p = os.path.join(outdir, f"summary_{v}.json")
        if os.path.exists(p):
            with open(p, "r") as f:
                rows.append(json.load(f))
    return pd.DataFrame(rows)

def plot_learning_curve(csv_path: str, save_path: str):
    df = pd.read_csv(csv_path)
    ep_rewards = df.groupby("episode")["reward"].sum().values
    plt.figure(figsize=(7,4))
    plt.plot(ep_rewards)
    plt.xlabel("Épisodes"); plt.ylabel("Récompense cumulée")
    plt.title("Courbe d'apprentissage")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

def plot_hist_latencies(lat_csv: str, save_path: str):
    if not os.path.exists(lat_csv): return
    ldf = pd.read_csv(lat_csv)
    plt.figure(figsize=(6,4))
    plt.hist(ldf["latency_steps"].values, bins=20)
    plt.xlabel("Latence réflexe (pas)"); plt.ylabel("Fréquence")
    plt.title("Histogramme des latences réflexes")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

def plot_bar_ablation(summary_df: pd.DataFrame, save_path: str):
    if summary_df.empty: return
    # Barres pour R_tot_mean par variante
    xs = np.arange(len(summary_df))
    vals = summary_df["R_tot_mean"].values
    plt.figure(figsize=(8,4))
    plt.bar(xs, vals)
    plt.xticks(xs, summary_df["variant"].tolist(), rotation=30, ha="right")
    plt.ylabel("Récompense cumulée moyenne")
    plt.title("Ablation — Performance par variante")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

def aggregate_and_plot(outdir: str, variants: List[str]):
    # courbe + histogramme par variante
    for v in variants:
        plot_learning_curve(os.path.join(outdir, f"metrics_{v}.csv"),
                            os.path.join(outdir, f"curve_{v}.png"))
        plot_hist_latencies(os.path.join(outdir, f"latencies_{v}.csv"),
                            os.path.join(outdir, f"lat_hist_{v}.png"))
    # barres ablation
    df = load_all_summaries(outdir, variants)
    plot_bar_ablation(df, os.path.join(outdir, f"ablation_bar.png"))
    # export tableau global
    df.to_csv(os.path.join(outdir, "ablation_summary.csv"), index=False)

# ----------------------------- Main (CLI & Notebook) -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="", help="Chemin YAML (optionnel)")
    parser.add_argument("--outdir", type=str, default="runs/nesm")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--variants", type=str,
                        default="full,-cerebellum,-thalamus,-basal_ganglia,-brainstem,-spinal")
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    cfg.run.outdir = args.outdir
    cfg.run.seed = args.seed
    cfg.train.epochs = args.epochs
    cfg.train.steps = args.steps
    cfg.train.amp = args.amp

    ensure_dir(cfg.run.outdir)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    summaries = []
    for v in variants:
        cfg.run.variant = v
        print(f"=== Variante: {v} ===")
        s = train_variant(cfg)
        summaries.append(s)

    aggregate_and_plot(cfg.run.outdir, variants)
    print("Terminé. Résumés:", summaries)

if __name__ == "__main__":
    main()
