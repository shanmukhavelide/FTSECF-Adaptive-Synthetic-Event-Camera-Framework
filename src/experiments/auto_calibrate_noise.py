import cv2
import numpy as np
import matplotlib.pyplot as plt

# ── Configuration ─────────────────────────────────────────
TILE_SIZE    = 32
K            = 3        # upgraded from 2 — more physically meaningful
CAMERA_INDEX = 1
FIXED_THRESH = 30
READ_NOISE   = 1.0      # calibrated from dark frame measurement
SHOT_COEFF   = 0.1      # empirical — we tune this below

# ── Camera Setup ──────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ── Warmup ────────────────────────────────────────────────
print("Warming up camera...")
for _ in range(30):
    cap.read()
print("Done. Running FTSECF Phase 3 — press Q to quit")

# ── Physics-Based Threshold Map ───────────────────────────
def compute_threshold_map_physics(gray_frame):
    """
    T[i,j] = k × √(read_noise² + shot_coeff × mean[i,j])
    
    Physics justification:
    - read_noise²        : fixed electronic noise floor (constant)
    - shot_coeff × mean  : shot noise variance (grows with brightness)
    - √(sum)             : total noise std deviation
    - × k                : detection margin above noise floor
    """
    h, w   = gray_frame.shape
    t_rows = h // TILE_SIZE
    t_cols = w // TILE_SIZE
    T      = np.zeros((h, w), dtype=np.float32)

    for i in range(t_rows):
        for j in range(t_cols):
            tile = gray_frame[i*TILE_SIZE:(i+1)*TILE_SIZE,
                              j*TILE_SIZE:(j+1)*TILE_SIZE]
            mu   = np.mean(tile)

            # Physics-based noise model
            noise = np.sqrt(READ_NOISE**2 + SHOT_COEFF * mu)
            threshold = K * noise

            T[i*TILE_SIZE:(i+1)*TILE_SIZE,
              j*TILE_SIZE:(j+1)*TILE_SIZE] = threshold

    return T

# ── Event Generator ───────────────────────────────────────
def generate_events(diff, threshold_map):
    event_map        = np.zeros((*diff.shape, 3), dtype=np.uint8)
    on_mask          = diff >  threshold_map
    off_mask         = diff < -threshold_map
    event_map[on_mask]  = [255, 0,   0]   # BLUE = ON
    event_map[off_mask] = [0,   0, 255]   # RED  = OFF
    return event_map, np.sum(on_mask), np.sum(off_mask)

# ── First Frame ───────────────────────────────────────────
ret, frame = cap.read()
gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
h, w       = gray.shape
gray       = gray[:h - h%TILE_SIZE, :w - w%TILE_SIZE]
frame_prev = gray.astype(np.int32)

# ── Main Loop ─────────────────────────────────────────────
frame_count    = 0
save_requested = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w    = gray.shape
    gray    = gray[:h - h%TILE_SIZE, :w - w%TILE_SIZE]
    frame_t = gray.astype(np.int32)

    # Inter-frame difference — safe int32
    diff = frame_t - frame_prev

    # Pipeline A — Fixed threshold
    fixed_map              = np.full(diff.shape, FIXED_THRESH,
                                     dtype=np.float32)
    ev_fixed, on_f, off_f  = generate_events(diff, fixed_map)

    # Pipeline B — Physics-based adaptive threshold
    T_map                  = compute_threshold_map_physics(gray)
    ev_adapt, on_a, off_a  = generate_events(diff, T_map)

    # Overlay on frame
    frame_bgr      = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay_fixed  = cv2.addWeighted(frame_bgr, 0.5, ev_fixed, 0.5, 0)
    overlay_adapt  = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)

    # Labels
    cv2.putText(overlay_fixed,
                f"FIXED thresh={FIXED_THRESH} | ON:{on_f} OFF:{off_f}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    cv2.putText(overlay_adapt,
                f"PHYSICS k={K} rn={READ_NOISE} sc={SHOT_COEFF} | "
                f"ON:{on_a} OFF:{off_a}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)

    # Side by side
    combined = np.hstack([overlay_fixed, overlay_adapt])
    cv2.imshow("LEFT: Fixed  |  RIGHT: Physics-Based FTSECF", combined)

    # Print comparison
    total_f = on_f + off_f
    total_a = on_a + off_a
    reduction = ((total_f - total_a) / total_f * 100) if total_f > 0 else 0
    print(f"Fixed:{total_f:6d} events | "
          f"Adaptive:{total_a:6d} events | "
          f"Reduction: {reduction:.1f}%")

    # Save snapshot — press S
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        cv2.imwrite(f'phase3_physics_snapshot_{frame_count}.png', combined)
        print(f"Saved snapshot {frame_count}")
    if key == ord('q'):
        break

    frame_prev  = frame_t
    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print("Done.")