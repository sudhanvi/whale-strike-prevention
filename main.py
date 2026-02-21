"""
main.py
───────
Master pipeline for the Whale Strike Prevention System.
Runs all modules in sequence:
  1. whale_data.py       — generate / load oceanographic data
  2. whale_classifier.py — train & evaluate the ML detector
  3. ship_ais.py         — simulate AIS vessel tracking + alerts
  4. dispersal_sensor.py — simulate acoustic dispersal response

Usage:
  python main.py
"""

import sys
import time
from pathlib import Path

def banner(title: str):
    print("\n" + "█"*60)
    print(f"  {title}")
    print("█"*60)


def run_pipeline():
    start = time.time()

    # ── Step 1: Data generation ───────────────────────────────────────────
    banner("STEP 1/4 — Generating Oceanographic Data")
    from whale_data import build_dataset, plot_sst_pixel, plot_feature_distributions
    df = build_dataset()
    plot_sst_pixel()
    plot_feature_distributions(df)

    # ── Step 2: ML classifier ─────────────────────────────────────────────
    banner("STEP 2/4 — Training Whale Detection Classifier")
    from whale_classifier import (
        load_data, build_and_evaluate,
        plot_classification_results, plot_feature_importance, save_model
    )
    X, y, df_ml = load_data()
    model, X_train, X_test, y_train, y_test, y_pred, y_proba = \
        build_and_evaluate(X, y)
    plot_classification_results(model, X_test, y_test, y_pred, y_proba)
    plot_feature_importance(model)
    save_model(model)

    # ── Step 3: AIS alert system ──────────────────────────────────────────
    banner("STEP 3/4 — Running AIS Ship Tracking & Alert Engine")
    from ship_ais import simulate_scenario, run_alert_engine, \
                         plot_ship_tracks, save_alert_log
    vessels, pods, now = simulate_scenario(n_vessels=6, n_pods=8)
    alerts = run_alert_engine(vessels, pods, lookahead_min=30)
    plot_ship_tracks(vessels, pods, alerts)
    save_alert_log(alerts)

    # Print alert summary
    n_crit = sum(1 for a in alerts if a.alert_level == "CRITICAL")
    n_warn = len(alerts) - n_crit
    print(f"\n  → {len(alerts)} alerts raised: {n_crit} CRITICAL, {n_warn} WARNING")
    for a in alerts[:5]:
        icon = "🔴" if a.alert_level == "CRITICAL" else "🟠"
        print(f"  {icon}  {a.vessel_name}  —  {a.distance_km:.1f} km from pod")

    # ── Step 4: Dispersal sensor ──────────────────────────────────────────
    banner("STEP 4/4 — Acoustic Dispersal Sensor Simulation")
    from dispersal_sensor import (
        simulate_dispersal_event, plot_dispersal, save_sensor_log
    )
    activations, animals = simulate_dispersal_event(
        pod_size=6, ship_heading_deg=315.0, ship_distance_km=2.5
    )
    plot_dispersal(animals, activations, ship_heading_deg=315.0,
                   ship_distance_km=2.5)
    save_sensor_log(activations)

    # ── Summary ───────────────────────────────────────────────────────────
    elapsed = time.time() - start
    banner(f"PIPELINE COMPLETE  ({elapsed:.1f}s)")
    out = Path("outputs")
    print("\n  Output files:")
    for f in sorted(out.iterdir()):
        size = f.stat().st_size
        print(f"    📄  {f.name:<35}  {size/1024:.1f} KB")
    print()


if __name__ == "__main__":
    run_pipeline()
