import cv2
import numpy as np

# ── Configuration ─────────────────────────────────────────
TILE_SIZE    = 32
K            = 3
CAMERA_INDEX = 0
FIXED_THRESH = 30
READ_NOISE   = 1.0
SHOT_COEFF   = 0.1

# ── Camera Setup ──────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ── Warmup ────────────────────────────────────────────────
print("Warming up camera...")
for _ in range(30):
    cap.read()
print("Done. Running FTSECF Phase 3 — press Q to quit, S to save")

# ── Physics-Based Threshold Map ───────────────────────────
def compute_threshold_map_physics(gray_frame):
    """
    T[i,j] = k x sqrt(read_noise^2 + shot_coeff x mean[i,j])

    Physics justification:
    - read_noise^2       : fixed electronic noise floor
    - shot_coeff x mean  : shot noise variance (grows with brightness)
    - sqrt(sum)          : total noise std deviation
    - x k                : detection margin above noise floor
    """
    h, w   = gray_frame.shape
    t_rows = h // TILE_SIZE
    t_cols = w // TILE_SIZE
    T      = np.zeros((h, w), dtype=np.float32)

    for i in range(t_rows):
        for j in range(t_cols):
            tile = gray_frame[i*TILE_SIZE:(i+1)*TILE_SIZE,
                              j*TILE_SIZE:(j+1)*TILE_SIZE]
            mu        = np.mean(tile)
            noise     = np.sqrt(READ_NOISE**2 + SHOT_COEFF * mu)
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
    return event_map, int(np.sum(on_mask)), int(np.sum(off_mask))

# ── Event Count Summary ───────────────────────────────────
def print_summary(total_f, total_a):
    if total_f == 0 and total_a == 0:
        print("Fixed:     0 | Adaptive:     0 | Static scene — zero events ✅")
    elif total_f > total_a:
        reduction = (total_f - total_a) / max(total_f, 1) * 100
        print(f"Fixed:{total_f:6d} | Adaptive:{total_a:6d} | "
              f"Noise reduction:    {reduction:.1f}% "
              f"← adaptive rejects noise in bright region ✅")
    elif total_a > total_f:
        gain = (total_a - total_f) / max(total_a, 1) * 100
        print(f"Fixed:{total_f:6d} | Adaptive:{total_a:6d} | "
              f"Sensitivity gain:   {gain:.1f}% "
              f"← adaptive detects real events in dark region ✅")
    else:
        print(f"Fixed:{total_f:6d} | Adaptive:{total_a:6d} | Equal events")

# ── First Frame ───────────────────────────────────────────
ret, frame = cap.read()
gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
h, w       = gray.shape
gray       = gray[:h - h%TILE_SIZE, :w - w%TILE_SIZE]
frame_prev = gray.astype(np.int32)

print(f"Frame: {gray.shape} | "
      f"Tile grid: {h//TILE_SIZE}x{w//TILE_SIZE} = "
      f"{(h//TILE_SIZE)*(w//TILE_SIZE)} tiles")

# ── Main Loop ─────────────────────────────────────────────
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Current frame — int32 prevents uint8 wraparound bug
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w    = gray.shape
    gray    = gray[:h - h%TILE_SIZE, :w - w%TILE_SIZE]
    frame_t = gray.astype(np.int32)

    # Inter-frame difference
    diff = frame_t - frame_prev

    # ── Pipeline A: Fixed threshold ────────────────────────
    fixed_map             = np.full(diff.shape, FIXED_THRESH,
                                    dtype=np.float32)
    ev_fixed, on_f, off_f = generate_events(diff, fixed_map)
    total_f               = on_f + off_f

    # ── Pipeline B: Physics-based adaptive threshold ───────
    T_map                 = compute_threshold_map_physics(gray)
    ev_adapt, on_a, off_a = generate_events(diff, T_map)
    total_a               = on_a + off_a

    # ── Overlay events on frame ────────────────────────────
    frame_bgr     = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay_fixed = cv2.addWeighted(frame_bgr, 0.5, ev_fixed, 0.5, 0)
    overlay_adapt = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)

    # ── Labels on display ──────────────────────────────────
    cv2.putText(overlay_fixed,
                f"FIXED thresh={FIXED_THRESH} | "
                f"ON:{on_f} OFF:{off_f} Total:{total_f}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1)

    cv2.putText(overlay_adapt,
                f"PHYSICS k={K} rn={READ_NOISE} sc={SHOT_COEFF} | "
                f"ON:{on_a} OFF:{off_a} Total:{total_a}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1)

    # ── Regime label — explain what's happening ────────────
    if total_f == 0 and total_a == 0:
        regime = "STATIC — zero events both pipelines"
        color  = (0, 255, 0)
    elif total_f > total_a:
        pct    = (total_f - total_a) / max(total_f, 1) * 100
        regime = f"BRIGHT REGIME — noise reduction {pct:.1f}%"
        color  = (0, 255, 255)
    else:
        pct    = (total_a - total_f) / max(total_a, 1) * 100
        regime = f"DARK REGIME — sensitivity gain {pct:.1f}%"
        color  = (0, 165, 255)

    # Draw regime label across full combined width
    combined = np.hstack([overlay_fixed, overlay_adapt])
    cv2.putText(combined, regime,
                (10, combined.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 1)

    cv2.imshow("LEFT: Fixed Threshold  |  RIGHT: Physics FTSECF", combined)

    # ── Terminal output ────────────────────────────────────
    print_summary(total_f, total_a)

    # ── Key controls ──────────────────────────────────────
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        fname = f'ftsecf_phase3_frame{frame_count}.png'
        cv2.imwrite(fname, combined)
        print(f">>> Saved: {fname}")
    if key == ord('q'):
        break

    frame_prev  = frame_t
    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print(f"Session complete. {frame_count} frames processed.")