# Frame threshold synthesis event capture fusion

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Configuration
TILE_SIZE    = 32
K            = 2
CAMERA_INDEX = 0
FIXED_THRESH = 30

# Camera Setup
cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Warmup
print("Warming up camera...")
for _ in range(30):
    cap.read()
print("Done. Running FTSECF loop — press Q to quit")

# Compute threshold map for a frame
def compute_threshold_map(gray_frame):
    h, w    = gray_frame.shape
    t_rows  = h // TILE_SIZE
    t_cols  = w // TILE_SIZE
    T       = np.zeros((h, w), dtype=np.float32)

    for i in range(t_rows):
        for j in range(t_cols):
            tile  = gray_frame[i*TILE_SIZE:(i+1)*TILE_SIZE,
                               j*TILE_SIZE:(j+1)*TILE_SIZE]
            mu    = np.mean(tile)
            sigma = np.std(tile)
            T[i*TILE_SIZE:(i+1)*TILE_SIZE,
              j*TILE_SIZE:(j+1)*TILE_SIZE] = mu + K * sigma
    return T

# Generate event map
def generate_events(diff, threshold_map):
    event_map = np.zeros((diff.shape[0], diff.shape[1], 3),
                         dtype=np.uint8)

    on_mask  = diff >  threshold_map   # brightness increased
    off_mask = diff < -threshold_map   # brightness decreased

    event_map[on_mask]  = [255, 0,   0]  # BLUE  = ON  event
    event_map[off_mask] = [0,   0, 255]  # RED   = OFF event

    return event_map, np.sum(on_mask), np.sum(off_mask)

# Capture first frame
ret, frame     = cap.read()
frame_prev     = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
h, w           = frame_prev.shape
frame_prev     = frame_prev[:h - h % TILE_SIZE,
                             :w - w % TILE_SIZE].astype(np.int32)

print(f"Frame size: {frame_prev.shape} | Tile grid: "
      f"{frame_prev.shape[0]//TILE_SIZE}×"
      f"{frame_prev.shape[1]//TILE_SIZE}")

# Main Loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Current frame — int32 to prevent uint8 wraparound bug
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w   = gray.shape
    gray   = gray[:h - h % TILE_SIZE,
                  :w - w % TILE_SIZE]
    frame_t = gray.astype(np.int32)

    # Inter-frame difference (safe: int32)
    diff = frame_t - frame_prev

    # Pipeline A: Fixed threshold (comparison)
    fixed_map          = np.full(diff.shape, FIXED_THRESH,
                                 dtype=np.float32)
    events_fixed, on_f, off_f = generate_events(diff, fixed_map)

    # Pipeline B: Adaptive threshold (your algorithm)
    T_map                      = compute_threshold_map(gray)
    events_adaptive, on_a, off_a = generate_events(diff, T_map)

    # Overlay events on original frame
    frame_bgr   = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    overlay_fixed    = cv2.addWeighted(frame_bgr, 0.5,
                                       events_fixed,    0.5, 0)
    overlay_adaptive = cv2.addWeighted(frame_bgr, 0.5,
                                       events_adaptive, 0.5, 0)

    # Labels
    cv2.putText(overlay_fixed,
                f"FIXED  thresh={FIXED_THRESH} | "
                f"ON:{on_f} OFF:{off_f}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1)

    cv2.putText(overlay_adaptive,
                f"ADAPTIVE k={K} | "
                f"ON:{on_a} OFF:{off_a}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 1)

    # Side by side display
    combined = np.hstack([overlay_fixed, overlay_adaptive])
    cv2.imshow("LEFT: Fixed Threshold  |  RIGHT: Adaptive (FTSECF)",
               combined)

    # Print event counts
    print(f"Fixed  — ON:{on_f:5d} OFF:{off_f:5d} | "
          f"Adaptive — ON:{on_a:5d} OFF:{on_a:5d}")

    # Update previous frame
    frame_prev = frame_t

    os.makedirs(os.path.join('results', 'figures'), exist_ok=True)
    cv2.imwrite(os.path.join('results', 'figures', 'phase2_event_comparison.png'), combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Done.")