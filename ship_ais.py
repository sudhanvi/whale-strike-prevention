"""
ship_ais.py
───────────
Simulates AIS (Automatic Identification System) vessel tracking for the
Norwegian Sea and computes real-time proximity alerts when a ship's projected
path intersects a whale detection zone.

In a real deployment this module would subscribe to an AIS feed (e.g.
BarentsWatch, MarineTraffic API, or onboard NMEA-0183 serial stream).

Outputs
  • ship_tracks.png  – vessel paths overlaid on whale detection grid
  • ais_alerts.csv   – log of triggered alerts
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from dataclasses import dataclass, field
from typing import List, Tuple
from pathlib import Path
from datetime import datetime, timedelta

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)

# ── Norwegian Sea bounding box (lon/lat) ────────────────────────────────────
LON_MIN, LON_MAX = 15.0, 20.0
LAT_MIN, LAT_MAX = 70.0, 75.0

# Alert zones: distance thresholds
ALERT_DISTANCE_KM = 10.0   # warn if ship < 10 km from whale pod
CRITICAL_DISTANCE_KM = 3.0  # critical alert → trigger dispersal sensor


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class WhaleDetection:
    lon: float
    lat: float
    confidence: float          # model probability [0, 1]
    pod_size_estimate: int     # estimated animals
    timestamp: datetime


@dataclass
class Vessel:
    mmsi: str                  # Maritime Mobile Service Identity
    name: str
    vessel_type: str           # "cruise", "cargo", "tanker", "fishing"
    length_m: float
    speed_kn: float            # knots
    heading_deg: float         # degrees
    lon: float
    lat: float
    timestamp: datetime
    track: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class Alert:
    vessel_mmsi: str
    vessel_name: str
    whale_lon: float
    whale_lat: float
    distance_km: float
    confidence: float
    alert_level: str           # "WARNING" | "CRITICAL"
    timestamp: datetime
    action_taken: str


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────
def haversine_km(lon1, lat1, lon2, lat2) -> float:
    """Great-circle distance in km."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def project_position(vessel: Vessel, minutes: float) -> Tuple[float, float]:
    """
    Dead-reckoning: project vessel position `minutes` ahead.
    1 knot ≈ 1.852 km/h.  Norwegian Sea: 1° lat ≈ 111 km, 1° lon ≈ 38 km.
    """
    dist_km = vessel.speed_kn * 1.852 * (minutes / 60.0)
    hdg_rad = np.radians(vessel.heading_deg)
    dlat = (dist_km * np.cos(hdg_rad)) / 111.0
    dlon = (dist_km * np.sin(hdg_rad)) / 38.0
    return vessel.lon + dlon, vessel.lat + dlat


# ─────────────────────────────────────────────────────────────────────────────
# Simulate scenario
# ─────────────────────────────────────────────────────────────────────────────
def simulate_scenario(n_vessels: int = 6, n_pods: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    now = datetime(2025, 3, 15, 14, 0, 0)

    # Whale detections (from classifier output in a real system)
    pods = [
        WhaleDetection(
            lon=rng.uniform(LON_MIN, LON_MAX),
            lat=rng.uniform(LAT_MIN, LAT_MAX),
            confidence=rng.uniform(0.70, 0.99),
            pod_size_estimate=rng.integers(2, 12),
            timestamp=now,
        )
        for _ in range(n_pods)
    ]

    vessel_names = ["MS Trollfjord", "MV Arctic Spirit", "CS Nordic Star",
                    "TS Barents Queen", "MV Svalbard", "CS Fjordland"]
    v_types = ["cruise", "cargo", "cruise", "tanker", "cargo", "cruise"]
    lengths = [135, 210, 180, 260, 195, 145]
    speeds  = [rng.uniform(10, 18) for _ in range(n_vessels)]
    headings= [rng.uniform(0, 360) for _ in range(n_vessels)]

    vessels = [
        Vessel(
            mmsi=f"2579{1000+i}",
            name=vessel_names[i],
            vessel_type=v_types[i],
            length_m=lengths[i],
            speed_kn=speeds[i],
            heading_deg=headings[i],
            lon=rng.uniform(LON_MIN, LON_MAX),
            lat=rng.uniform(LAT_MIN, LAT_MAX),
            timestamp=now,
        )
        for i in range(n_vessels)
    ]

    return vessels, pods, now


# ─────────────────────────────────────────────────────────────────────────────
# Alert engine
# ─────────────────────────────────────────────────────────────────────────────
def run_alert_engine(vessels: List[Vessel],
                     pods: List[WhaleDetection],
                     lookahead_min: int = 30) -> List[Alert]:
    """
    For each vessel, check current position AND projected position in
    `lookahead_min` minutes against every whale detection zone.
    """
    alerts: List[Alert] = []

    for v in vessels:
        proj_lon, proj_lat = project_position(v, lookahead_min)
        v.track = [(v.lon, v.lat), (proj_lon, proj_lat)]

        for pod in pods:
            # Current distance
            d_now = haversine_km(v.lon, v.lat, pod.lon, pod.lat)
            # Projected distance
            d_proj = haversine_km(proj_lon, proj_lat, pod.lon, pod.lat)
            d_min  = min(d_now, d_proj)

            if d_min <= ALERT_DISTANCE_KM:
                level  = "CRITICAL" if d_min <= CRITICAL_DISTANCE_KM else "WARNING"
                action = (
                    "DISPERSAL SENSOR ACTIVATED — emitting 200 Hz acoustic pulse"
                    if level == "CRITICAL"
                    else "Rerouting advisory sent to bridge + coast guard"
                )
                alerts.append(Alert(
                    vessel_mmsi=v.mmsi,
                    vessel_name=v.name,
                    whale_lon=pod.lon,
                    whale_lat=pod.lat,
                    distance_km=round(d_min, 2),
                    confidence=pod.confidence,
                    alert_level=level,
                    timestamp=v.timestamp,
                    action_taken=action,
                ))

    # Sort by distance (most urgent first)
    alerts.sort(key=lambda a: a.distance_km)
    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# Visualise
# ─────────────────────────────────────────────────────────────────────────────
VESSEL_COLORS = {
    "cruise": "#1565C0",
    "cargo":  "#558B2F",
    "tanker": "#E65100",
    "fishing":"#6A1B9A",
}

def plot_ship_tracks(vessels, pods, alerts, save: bool = True):
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_facecolor("#D6EAF8")

    # Alert zone circles
    plotted_alert_lons = set()
    for alert in alerts:
        radius_deg = ALERT_DISTANCE_KM / 111.0
        circle = plt.Circle(
            (alert.whale_lon, alert.whale_lat),
            radius_deg,
            color="#E53935" if alert.alert_level == "CRITICAL" else "#FB8C00",
            alpha=0.15, linewidth=0,
        )
        ax.add_patch(circle)

    # Whale pods
    for pod in pods:
        ax.scatter(pod.lon, pod.lat, marker="*", s=200,
                   c="#1B5E20", zorder=5, label="_nolegend_")
        ax.annotate(
            f"🐋 {pod.pod_size_estimate} whales\n{pod.confidence:.0%} conf.",
            (pod.lon, pod.lat),
            textcoords="offset points", xytext=(8, 4),
            fontsize=7, color="#1B5E20",
        )

    # Vessel tracks
    plotted_types = set()
    for v in vessels:
        c = VESSEL_COLORS.get(v.vessel_type, "#333")
        lons = [p[0] for p in v.track]
        lats = [p[1] for p in v.track]
        lbl  = v.vessel_type if v.vessel_type not in plotted_types else "_"
        ax.plot(lons, lats, "-", color=c, lw=1.8, alpha=0.8, label=lbl)
        ax.plot(lons[0], lats[0], "s", color=c, ms=8, zorder=6)
        ax.annotate(v.name, (lons[0], lats[0]),
                    textcoords="offset points", xytext=(5, -10),
                    fontsize=7, color=c, fontstyle="italic")
        # Arrow showing direction
        if len(lons) >= 2:
            ax.annotate("", xy=(lons[-1], lats[-1]),
                        xytext=(lons[0], lats[0]),
                        arrowprops=dict(arrowstyle="->", color=c,
                                        lw=1.5, mutation_scale=12))
        plotted_types.add(v.vessel_type)

    # Legend
    legend_elements = [
        mpatches.Patch(color=VESSEL_COLORS[t], label=t.capitalize())
        for t in VESSEL_COLORS
    ]
    legend_elements += [
        plt.Line2D([0], [0], marker="*", color="w",
                   markerfacecolor="#1B5E20", ms=12, label="Whale pod"),
        mpatches.Patch(color="#E53935", alpha=0.4, label="Critical zone (3 km)"),
        mpatches.Patch(color="#FB8C00", alpha=0.4, label="Warning zone (10 km)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8,
              framealpha=0.85)

    n_crit = sum(1 for a in alerts if a.alert_level == "CRITICAL")
    n_warn = len(alerts) - n_crit
    ax.set_title(
        f"Norwegian Sea — Whale Strike Prevention\n"
        f"Vessels: {len(vessels)}  |  Pods detected: {len(pods)}  |  "
        f"Alerts: {n_crit} CRITICAL, {n_warn} WARNING",
        fontsize=11, fontweight="bold",
    )
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.grid(True, alpha=0.3, linestyle="--")

    if save:
        fig.savefig(OUT_DIR / "ship_tracks.png", dpi=150, bbox_inches="tight")
        print("[ship_ais] Ship track plot saved.")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Save alert log
# ─────────────────────────────────────────────────────────────────────────────
def save_alert_log(alerts: List[Alert]):
    rows = [
        {
            "timestamp":     a.timestamp.isoformat(),
            "alert_level":   a.alert_level,
            "vessel_name":   a.vessel_name,
            "vessel_mmsi":   a.vessel_mmsi,
            "distance_km":   a.distance_km,
            "whale_lon":     a.whale_lon,
            "whale_lat":     a.whale_lat,
            "whale_confidence": a.confidence,
            "action_taken":  a.action_taken,
        }
        for a in alerts
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ais_alerts.csv", index=False)
    print(f"[ship_ais] Alert log saved — {len(alerts)} alerts.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    vessels, pods, now = simulate_scenario(n_vessels=6, n_pods=8)
    alerts = run_alert_engine(vessels, pods, lookahead_min=30)

    print(f"\n{'='*60}")
    print(f"  ALERT SUMMARY  —  {now.strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"{'='*60}")
    for a in alerts[:10]:   # print top 10
        icon = "🔴" if a.alert_level == "CRITICAL" else "🟠"
        print(f"{icon} [{a.alert_level}]  {a.vessel_name}  "
              f"→  {a.distance_km:.1f} km from pod  "
              f"(conf. {a.confidence:.0%})")
        print(f"     Action: {a.action_taken}\n")

    plot_ship_tracks(vessels, pods, alerts)
    save_alert_log(alerts)
    print("[ship_ais] Done.")
