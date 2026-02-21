# 🐋 Whale Strike Prevention System
> Using satellite data, ML, and acoustic sensors to protect marine life in the Norwegian Sea

## Overview
A full-stack prototype for preventing fatal ship–whale collisions. The system:
1. **Detects** whale pods using multi-feature ML classification of oceanographic data
2. **Tracks** nearby vessels via simulated AIS (Automatic Identification System) feeds
3. **Alerts** ship bridges and coast guard when collision risk is detected
4. **Disperses** whale pods using a safe, graduated acoustic sensor buoy

---

## System Architecture

```
NOAA AVHRR SST ──┐
Sentinel-2 chl   ├──► whale_data.py ──► simulated_sst.csv
Hydrophone net   ┘         │
                            ▼
                   whale_classifier.py  (Random Forest, AUC=0.985)
                            │  whale pod detections
                            ▼
AIS ship feed  ──────► ship_ais.py ──► ALERT ENGINE ──► ais_alerts.csv
                            │                │
                            │          WARNING (10 km)
                            │          CRITICAL (3 km)
                            ▼                ▼
                   dispersal_sensor.py ◄─────┘
                   (200 Hz acoustic pulse — graduated, safe)
```

---

## Modules

### `whale_data.py` — Oceanographic Feature Engineering
Generates (or loads from GEE) a multi-feature dataset per 1 km satellite pixel:

| Feature | Description | Whale signature |
|---------|-------------|-----------------|
| SST | Sea surface temperature (°C) | +0.15°C near pods |
| Chlorophyll | Proxy for krill density (mg/m³) | 2× higher |
| Acoustic (dB) | Hydrophone energy 20–200 Hz | +13 dB (vocalisations) |
| Depth (m) | Bathymetric depth | Shallower feeding zones |
| Current (m/s) | Surface current speed | Moderate (0.35 m/s) |

### `whale_classifier.py` — ML Detection
- **Model**: Random Forest (300 trees, balanced class weights)
- **CV ROC-AUC**: 0.985 ± 0.005
- **Test Accuracy**: 96.0%
- **Key feature**: Acoustic energy (most discriminative sensor)
- Outputs confusion matrix, ROC curve, precision-recall curve, feature importance

### `ship_ais.py` — Vessel Tracking & Alert Engine
- Ingests AIS position data (MMSI, heading, speed, position)
- Dead-reckoning projection 30 minutes ahead
- Two-level alert system:
  - **WARNING** (< 10 km): Rerouting advisory to bridge + coast guard
  - **CRITICAL** (< 3 km): Triggers dispersal sensor activation

### `dispersal_sensor.py` — Acoustic Dispersal Buoy (Core Innovation)
The hardware concept: a moored or autonomous buoy carrying a directional
200 Hz transducer.

**Scientific basis**: Fin whales (*Balaenoptera physalus*) and humpbacks
(*Megaptera novaeangliae*) exhibit avoidance behaviour at received levels
≥ 140 dB re 1 µPa at 200 Hz — well below the injury threshold of 180 dB.

**Graduated activation protocol**:
| Level | Source (dB) | Avoidance radius | Trigger |
|-------|-------------|-----------------|---------|
| 1 | 145 dB | ~2 m | CRITICAL alert |
| 2 | 155 dB | ~6 m | No response after 60 s |
| 3 | 160 dB | ~10 m | No response after 120 s |

**Key design features**:
- Directional beam steered *away* from the pod, toward open water
- Stops immediately when whales move
- Every activation logged for regulatory review
- Well below navy sonar levels that cause strandings

---

## Results
- **Model AUC**: 0.985 (near-perfect separation using 5 features)
- **Whale SST**: ~8.15 °C (+0.15 °C anomaly vs background)
- **Most important sensor**: Acoustic energy (hydrophone), followed by chlorophyll
- **Dispersal**: 200 Hz pulse, max 160 dB — safe for marine mammals

---

## Setup
```bash
pip install -r requirements.txt

# For real satellite data (optional):
earthengine authenticate     # NOAA AVHRR SST via Google Earth Engine
# Set up BarentsWatch API key for live AIS data

python main.py               # runs all 4 steps
```

---

## Next Steps (PhD Roadmap)
1. **Real data**: Connect to live NOAA AVHRR + hydrophone arrays
2. **Sentinel-2**: Add 10 m RGB/NIR imagery for surface detection
3. **Live AIS**: Integrate BarentsWatch or MarineTraffic API
4. **Hardware prototype**: Build and deploy sensor buoy in tank tests
5. **Field trial**: Partner with Norwegian Coast Guard / Hurtigruten
6. **Regulatory approval**: Work with IMO on acoustic emission standards

---

## References
- Nowacek et al. (2004) — Right whales ignore ships but respond to alerting stimuli. *Proc. R. Soc.*
- Southall et al. (2019) — Marine Mammal Noise Exposure Criteria
- IMO (2014) — Guidelines for the Reduction of Underwater Noise from Commercial Shipping
