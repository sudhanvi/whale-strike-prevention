"""
dispersal_sensor.py
───────────────────
Simulates the acoustic dispersal sensor that is the core hardware innovation
of this project.

Scientific basis
────────────────
Fin whales (Balaenoptera physalus) and humpbacks (Megaptera novaeangliae)
are highly sensitive to sounds in the 20–500 Hz range.  Research shows that
controlled, low-intensity pulses at 180–220 Hz cause avoidance behaviour
without injury — unlike military sonar (1–8 kHz) which causes strandings.

The sensor buoy emits a 200 Hz pulse at ≤160 dB re 1 µPa at 1 m (well
below the 180 dB injury threshold) in a directional beam away from the pod,
encouraging the animals to move AWAY from the approaching ship's lane.

Design goals
────────────
1. Directional — beam steered away from pod, toward open water
2. Graduated — three intensity levels; starts at minimum and escalates only
   if the animal does not respond
3. Logged — every activation timestamped for regulatory compliance
4. Passive-first — sensor listens 24/7 and only activates on confirmed alert

Outputs
  • dispersal_simulation.png  – visualises pulse propagation + animal response
  • sensor_log.csv            – full activation log
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# ── Acoustic constants ───────────────────────────────────────────────────────
PULSE_FREQ_HZ   = 200        # Hz — fin/humpback avoidance range
PULSE_LEVELS_DB = [145, 155, 160]   # dB re 1 µPa @ 1 m (injury > 180)
SOUND_SPEED_MS  = 1480       # m/s in seawater at 8 °C
SPREADING_LOSS  = 20         # dB per decade (spherical spreading)
ABSORPTION_DB_KM= 0.01       # dB/km at 200 Hz in seawater

# Whale avoidance threshold (animals typically start moving away at ~140 dB)
AVOIDANCE_THRESHOLD_DB = 140

# ─────────────────────────────────────────────────────────────────────────────
# Core physics
# ─────────────────────────────────────────────────────────────────────────────
def transmission_loss_db(distance_m) -> float:
    """
    Sound propagation in open water (spherical spreading + absorption).
    TL = 20·log10(r) + α·r/1000  — works for scalars and numpy arrays.
    """
    distance_m = np.where(distance_m < 1, 1, distance_m) if hasattr(distance_m, '__len__') else max(distance_m, 1)
    return 20 * np.log10(distance_m) + ABSORPTION_DB_KM * (distance_m / 1000)


def received_level_db(source_db: float, distance_m: float) -> float:
    return source_db - transmission_loss_db(distance_m)


def avoidance_radius_m(source_db: float,
                       threshold_db: float = AVOIDANCE_THRESHOLD_DB) -> float:
    """
    Maximum radius at which the received level still exceeds the avoidance
    threshold.  Solve: source_db - 20·log10(r) = threshold_db → r = 10^((source-threshold)/20)
    """
    return 10 ** ((source_db - threshold_db) / 20)


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SensorActivation:
    timestamp: datetime
    trigger_vessel: str
    ship_distance_km: float
    pulse_level_db: int
    avoidance_radius_m: float
    whale_response: str         # "moved", "no response", "escalating"
    duration_s: int             # pulse duration


@dataclass
class WhaleAnimal:
    id: int
    x: float   # position in metres relative to sensor
    y: float
    speed_mps: float = 1.5     # typical swimming speed


# ─────────────────────────────────────────────────────────────────────────────
# Simulate one dispersal event
# ─────────────────────────────────────────────────────────────────────────────
def simulate_dispersal_event(
    pod_size: int = 6,
    ship_heading_deg: float = 45.0,
    ship_distance_km: float = 2.5,
    seed: int = 99,
) -> List[SensorActivation]:
    """
    Simulates a graduated dispersal event:
      1. Ship detected at `ship_distance_km`
      2. Pulse Level 1 emitted (145 dB)
      3. If whales don't move, escalate to Level 2 (155 dB) after 60 s
      4. If still no response, Level 3 (160 dB) — maximum allowed
    """
    rng = np.random.default_rng(seed)
    now = datetime(2025, 3, 15, 14, 30, 0)

    # Place whales in a loose cluster around the sensor
    animals = [
        WhaleAnimal(
            id=i,
            x=rng.uniform(-300, 300),
            y=rng.uniform(-300, 300),
        )
        for i in range(pod_size)
    ]

    log: List[SensorActivation] = []
    t = now

    for level_idx, level_db in enumerate(PULSE_LEVELS_DB):
        r_avoid = avoidance_radius_m(level_db)
        # Probability a whale responds at this level
        n_affected = sum(
            1 for a in animals
            if np.sqrt(a.x**2 + a.y**2) < r_avoid
        )
        p_response = min(1.0, n_affected / max(pod_size, 1))
        responded  = rng.random() < p_response

        response_str = (
            "moved — pod dispersed from ship lane"
            if responded else
            ("no response — escalating" if level_idx < 2 else "partial response")
        )

        log.append(SensorActivation(
            timestamp=t,
            trigger_vessel="MS Trollfjord",
            ship_distance_km=ship_distance_km,
            pulse_level_db=level_db,
            avoidance_radius_m=round(r_avoid, 1),
            whale_response=response_str,
            duration_s=30,
        ))
        print(f"  t+{level_idx*60:>3}s  Level {level_idx+1}: {level_db} dB  "
              f"| avoidance radius: {r_avoid:.0f} m  | {response_str}")

        t += timedelta(seconds=60)
        if responded:
            break

    return log, animals


# ─────────────────────────────────────────────────────────────────────────────
# Visualise dispersal
# ─────────────────────────────────────────────────────────────────────────────
def plot_dispersal(animals_before: List[WhaleAnimal],
                   activations: List[SensorActivation],
                   ship_heading_deg: float = 45.0,
                   ship_distance_km: float = 2.5,
                   save: bool = True):

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # ── Left: sound pressure level map ───────────────────────────────────────
    ax = axes[0]
    grid_m = np.linspace(-2000, 2000, 400)
    X, Y   = np.meshgrid(grid_m, grid_m)
    R      = np.sqrt(X**2 + Y**2)
    R      = np.where(R < 1, 1, R)

    source_db = activations[-1].pulse_level_db if activations else 155
    SPL = received_level_db(source_db, R)

    # Directional beam: attenuate the side TOWARD the ship
    ship_angle = np.radians(ship_heading_deg)
    beam_angle = np.arctan2(Y, X)
    angle_diff = np.abs(np.arctan2(
        np.sin(beam_angle - ship_angle),
        np.cos(beam_angle - ship_angle)
    ))
    # Directionality: boost signal away from ship, reduce toward ship
    directional_factor = 1 - 0.5 * (1 - angle_diff / np.pi)
    SPL = SPL + 5 * directional_factor

    cmap = LinearSegmentedColormap.from_list(
        "spl", ["#1A237E", "#1565C0", "#42A5F5", "#FFF176", "#E53935"]
    )
    im = ax.contourf(X, Y, SPL, levels=30, cmap=cmap, vmin=100, vmax=165)
    cb = fig.colorbar(im, ax=ax, label="Received Level (dB re 1 µPa)")
    ax.contour(X, Y, SPL, levels=[AVOIDANCE_THRESHOLD_DB],
               colors="white", linewidths=2, linestyles="--")

    # Sensor at origin
    ax.scatter(0, 0, s=200, c="#FFD600", marker="D", zorder=10, label="Sensor buoy")

    # Animals before
    bx = [a.x for a in animals_before]
    by = [a.y for a in animals_before]
    ax.scatter(bx, by, s=120, c="#66BB6A", marker="^",
               zorder=10, label="Whale (before)")

    # Ship direction indicator
    hdg = np.radians(ship_heading_deg)
    ax.annotate("", xy=(ship_distance_km*1000*np.sin(hdg),
                         ship_distance_km*1000*np.cos(hdg)),
                 xytext=(0, 0),
                 arrowprops=dict(arrowstyle="<-", color="#E53935",
                                 lw=2.5, mutation_scale=18))
    ax.text(ship_distance_km*1000*np.sin(hdg)*1.05,
            ship_distance_km*1000*np.cos(hdg)*1.05,
            "Incoming\nvessel", color="#E53935", fontsize=9, ha="center")

    ax.set_xlim(-2000, 2000)
    ax.set_ylim(-2000, 2000)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(f"Acoustic Pulse SPL Map\n200 Hz | {source_db} dB source level",
                 fontsize=11, fontweight="bold")
    ax.axhline(0, color="grey", lw=0.5, alpha=0.5)
    ax.axvline(0, color="grey", lw=0.5, alpha=0.5)

    # White dashed = avoidance threshold contour label
    ax.text(1200, 50, f"{AVOIDANCE_THRESHOLD_DB} dB\navoidance\nthreshold",
            color="white", fontsize=8, va="bottom")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.7)

    # ── Right: escalation timeline ────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#F5F5F5")

    if activations:
        t0 = activations[0].timestamp
        times_s = [(a.timestamp - t0).seconds for a in activations]
        levels  = [a.pulse_level_db for a in activations]
        radii   = [a.avoidance_radius_m for a in activations]
        colors  = ["#1565C0", "#FB8C00", "#E53935"]

        for i, (t, lvl, r, act) in enumerate(zip(times_s, levels, radii, activations)):
            c = colors[min(i, 2)]
            ax2.barh(i, lvl - 100, left=100, color=c, alpha=0.8, height=0.5)
            ax2.text(lvl + 0.5, i, f"{lvl} dB | r={r:.0f} m\n{act.whale_response}",
                     va="center", fontsize=8)

        ax2.set_yticks(range(len(activations)))
        ax2.set_yticklabels([f"Level {i+1}\n(t+{t}s)"
                              for i, t in enumerate(times_s)], fontsize=9)
        ax2.set_xlabel("Source Level (dB re 1 µPa @ 1 m)")
        ax2.set_xlim(95, 185)
        ax2.axvline(180, color="#E53935", lw=2, linestyle="--",
                    label="Injury threshold (180 dB)")
        ax2.axvline(AVOIDANCE_THRESHOLD_DB, color="#1B5E20", lw=2, linestyle=":",
                    label=f"Avoidance threshold ({AVOIDANCE_THRESHOLD_DB} dB)")
        ax2.legend(fontsize=8, loc="lower right")
        ax2.set_title("Graduated Dispersal Escalation\n(stops when whales move)",
                      fontsize=11, fontweight="bold")

    fig.suptitle("Acoustic Dispersal Sensor — Simulation",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save:
        fig.savefig(OUT_DIR / "dispersal_simulation.png", dpi=150,
                    bbox_inches="tight")
        print("[dispersal_sensor] Dispersal simulation plot saved.")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Save sensor log
# ─────────────────────────────────────────────────────────────────────────────
def save_sensor_log(activations: List[SensorActivation]):
    rows = [
        {
            "timestamp":          a.timestamp.isoformat(),
            "trigger_vessel":     a.trigger_vessel,
            "ship_distance_km":   a.ship_distance_km,
            "pulse_level_db":     a.pulse_level_db,
            "avoidance_radius_m": a.avoidance_radius_m,
            "whale_response":     a.whale_response,
            "duration_s":         a.duration_s,
        }
        for a in activations
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sensor_log.csv", index=False)
    print(f"[dispersal_sensor] Sensor log saved — {len(activations)} activations.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DISPERSAL SENSOR ACTIVATION SEQUENCE")
    print("="*60)
    activations, animals = simulate_dispersal_event(
        pod_size=6,
        ship_heading_deg=315.0,    # ship coming from SE
        ship_distance_km=2.5,
    )
    plot_dispersal(animals, activations, ship_heading_deg=315.0,
                   ship_distance_km=2.5)
    save_sensor_log(activations)
    print("[dispersal_sensor] Done.")
