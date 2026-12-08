# FTSECF — Adaptive Threshold Imaging Front-End based on Fusion of Neuromorphic & CMOS Sensors

**Frame-Thresholded Synthetic Event Camera Framework (FTSECF)**  
*Department of Electronics and Communication Engineering, Vasavi College of Engineering (Autonomous), Hyderabad (2025–26)*  
*Theme: Security and Defense Applications | ISRO RESPOND Basket 2025 (RES-SAC-2025-005)*

## Overview

FTSECF simulates neuromorphic Dynamic Vision Sensor (DVS) event generation in real time on CPU-only hardware using a standard commodity CMOS webcam (Lenovo 300 FHD at 640×480). Instead of applying a uniform global threshold, FTSECF divides frames into `32×32` pixel tiles and computes a spatially adaptive threshold from a calibrated CMOS photon-transfer noise model:

$$T[i,j] = k \sqrt{\sigma_{\text{read}}^2 + \alpha \cdot \mu[i,j]}$$

where $\sigma_{\text{read}} = 1.0\text{ ADU}$, $\alpha = 0.5$, and $k = 3$ (~0.3% theoretical Gaussian false-alarm rate). This yields two simultaneous operating regimes within a single live frame:
- **Sensitivity Gain (dim regions):** $T[i,j] < T_{\text{fixed}}$, recovering weak motion events missed by fixed thresholding.
- **Noise Reduction (bright regions):** $T[i,j] > T_{\text{fixed}}$, suppressing shot-noise-induced false events.

## Repository Structure

```text
├── docs/
│   ├── abstract/           # Project abstract (.docx, .pdf)
│   ├── poster/             # Project Expo poster (.pptx, .pdf)
│   ├── presentations/      # Project & DRDO presentations (.pptx)
│   └── report/             # Final TBP report (.docx, .pdf)
├── references/             # Literature survey reference papers (R1–R5)
├── results/
│   ├── figures/            # Phase visualization outputs & sample frames
│   └── captured_frames/    # Phase 4 runtime recordings (gitignored)
├── src/
│   ├── phases/             # Progressive 4-phase implementation
│   │   ├── phase1_tile_stats.py
│   │   ├── phase2_dual_pipeline.py
│   │   ├── phase3_physics_threshold.py
│   │   └── phase4_vectorized_pipeline.py
│   └── experiments/        # Camera diagnostics, auto-calibration & prototypes
│       ├── cam_test.py
│       ├── auto_calibrate_noise.py
│       ├── phase3_prototype_v1.py
│       └── phase3_cam1_test.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Running the Phases

Run commands from the repository root:

```bash
# Phase 1: Per-tile intensity statistics & threshold map visualization
python src/phases/phase1_tile_stats.py

# Phase 2: Real-time dual-pipeline comparison (Fixed vs. Statistical Adaptive)
python src/phases/phase2_dual_pipeline.py

# Phase 3: Physics-based photon-transfer adaptive threshold & diagnostics
python src/phases/phase3_physics_threshold.py

# Phase 4: NumPy-vectorized pipeline (~36 FPS) with automated 5% change-gated capture
python src/phases/phase4_vectorized_pipeline.py
```

### Calibration & Utilities

```bash
# Verify webcam feed and grayscale statistics
python src/experiments/cam_test.py

# Interactive dark-frame read noise & bright-frame shot-noise calibration
python src/experiments/auto_calibrate_noise.py
```

## Authors & Advisors

- **Authors:** Ibaad Ghori, Shaik Rafooz, Velide Shanmukha Srinivas
- **Advisors:** Dr. P Sathish, Dr. K Deepti
