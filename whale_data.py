"""
whale_data.py
─────────────
Simulates realistic multi-feature oceanographic data for the Norwegian Sea.
Replaces the single-SST approach with a richer feature set that a real
system would pull from NOAA AVHRR, Sentinel-2, and hydrophone networks.

Features generated per 1 km pixel:
  SST        – Sea-surface temperature (°C)
  chlorophyll– Proxy for krill/prey density (mg/m³)
  acoustic   – Hydrophone energy in 20-200 Hz band (dB re 1 µPa)
  depth      – Bathymetric depth (m, negative = deep)
  current    – Surface-current speed (m/s)
  label      – 1 = whale present, 0 = no whale
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
RNG = np.random.default_rng(42)

# ── Constants (Norwegian Sea, winter/spring) ─────────────────────────────────
N_WHALE    = 400   # pixels / observations with whale presence
N_NO_WHALE = 600   # pixels without whales (whales are rarer)

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Simulate pixel-level features
# ─────────────────────────────────────────────────────────────────────────────
def simulate_features(n: int, whale: bool) -> dict:
    """
    Returns a dict of feature arrays for `n` pixels.
    Whale pixels differ from no-whale pixels in biologically motivated ways:
      • Slightly warmer SST (thermal aggregation near upwelling edges)
      • Higher chlorophyll (whales aggregate where prey is dense)
      • Higher acoustic energy (whale vocalisations + prey noise)
      • Shallower depth band (fin/humpback feeding zones)
      • Moderate current speed (not too fast, not slack)
    """
    if whale:
        sst        = RNG.normal(8.15, 0.25, n)           # °C
        chlorophyll= RNG.gamma(shape=3, scale=0.6, size=n)  # mg/m³, skewed
        acoustic   = RNG.normal(118, 6, n)               # dB
        depth      = RNG.normal(-220, 60, n)             # m
        current    = RNG.normal(0.35, 0.10, n)           # m/s
    else:
        sst        = RNG.normal(8.00, 0.30, n)
        chlorophyll= RNG.gamma(shape=1.5, scale=0.4, size=n)
        acoustic   = RNG.normal(105, 8, n)
        depth      = RNG.normal(-400, 120, n)
        current    = RNG.normal(0.20, 0.12, n)

    return dict(
        SST=sst,
        chlorophyll=np.clip(chlorophyll, 0, None),
        acoustic_db=acoustic,
        depth_m=depth,
        current_mps=np.clip(current, 0, None),
        label=np.ones(n, dtype=int) if whale else np.zeros(n, dtype=int),
    )


def build_dataset() -> pd.DataFrame:
    whale    = simulate_features(N_WHALE,    whale=True)
    no_whale = simulate_features(N_NO_WHALE, whale=False)
    df = pd.concat([
        pd.DataFrame(whale),
        pd.DataFrame(no_whale),
    ], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(OUT_DIR / "simulated_sst.csv", index=False)
    print(f"[whale_data] Dataset saved → {N_WHALE + N_NO_WHALE} samples, "
          f"{df['label'].mean()*100:.1f}% whale.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Visualise the simulated pixel
# ─────────────────────────────────────────────────────────────────────────────
def plot_sst_pixel(save: bool = True):
    """Draw the 10×10 sub-pixel grid showing the whale thermal anomaly."""
    pixel = np.full((10, 10), 8.0)
    pixel[3:6, 3:6] = 8.2   # ~100 m whale pod within 1 km pixel

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(pixel, cmap="coolwarm", vmin=7.9, vmax=8.3)
    fig.colorbar(im, ax=ax, label="SST (°C)")
    ax.set_title("Simulated Whale Pod SST\n(1 km pixel, 100 m sub-grid)")
    ax.set_xlabel("Sub-pixel column (×100 m)")
    ax.set_ylabel("Sub-pixel row (×100 m)")
    rect = plt.Rectangle((2.5, 2.5), 3, 3,
                          linewidth=2, edgecolor="white", facecolor="none",
                          linestyle="--")
    ax.add_patch(rect)
    ax.text(4, 4.5, "Whale\npod", ha="center", va="center",
            color="white", fontsize=9, fontweight="bold")
    if save:
        fig.savefig(OUT_DIR / "whale_sst.png", dpi=150, bbox_inches="tight")
        print("[whale_data] SST pixel plot saved.")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Feature distribution overview
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_distributions(df: pd.DataFrame, save: bool = True):
    features = ["SST", "chlorophyll", "acoustic_db", "depth_m", "current_mps"]
    labels   = ["SST (°C)", "Chlorophyll (mg/m³)", "Acoustic (dB)",
                "Depth (m)", "Current (m/s)"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    colors = {1: "#1565C0", 0: "#B71C1C"}
    names  = {1: "Whale", 0: "No Whale"}

    for ax, feat, lbl in zip(axes, features, labels):
        for cls in [0, 1]:
            sub = df[df["label"] == cls][feat]
            ax.hist(sub, bins=30, alpha=0.65, color=colors[cls],
                    label=names[cls], density=True)
        ax.set_xlabel(lbl, fontsize=9)
        ax.set_ylabel("Density" if feat == "SST" else "")
        ax.set_title(feat, fontsize=10)

    handles = [mpatches.Patch(color=colors[c], label=names[c]) for c in [1, 0]]
    fig.legend(handles=handles, loc="upper right", fontsize=9)
    fig.suptitle("Feature Distributions: Whale vs. No-Whale Pixels", fontsize=12)
    plt.tight_layout()
    if save:
        fig.savefig(OUT_DIR / "feature_distributions.png", dpi=150,
                    bbox_inches="tight")
        print("[whale_data] Feature distributions saved.")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = build_dataset()
    plot_sst_pixel()
    plot_feature_distributions(df)
    print("[whale_data] Done.")
