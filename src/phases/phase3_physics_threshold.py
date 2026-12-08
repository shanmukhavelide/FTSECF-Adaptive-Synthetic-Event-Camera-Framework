import cv2
import numpy as np

# ── CONSTANTS ───────────────────────────────────────────────
TILE_SIZE    = 32
K            = 3        # 3-sigma detection (0.3% false alarm rate)
CAMERA_INDEX = 0        # Lenovo 300 FHD (0 = laptop built-in cam)
FIXED_THRESH = 15       # Fixed global threshold for comparison pipeline
READ_NOISE   = 1.0      # Calibrated read noise (counts) — dark frame measurement
SHOT_COEFF   = 0.5      # Empirically calibrated for Lenovo 300 FHD webcam

# ── CAMERA SETUP ────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Warmup — discard first 30 frames (auto-exposure settling)
print("Camera warming up...")
for _ in range(30):
    cap.read()
print("Done. Starting Phase 3 — Physics-Based Noise Model")
print("TIP: Point camera at a bright lamp/window for NOISE REDUCTION regime")
print("     Keep in dim room for SENSITIVITY GAIN regime")
print("     [DIAG] line shows max adaptive threshold vs fixed=30 crossover\n")


# ── PHYSICS-BASED THRESHOLD MAP ─────────────────────────────
def compute_threshold_map_physics(gray_frame):
    """
    T[i,j] = k * sqrt( read_noise^2 + shot_coeff * mean[i,j] )
    """
    h, w = gray_frame.shape
    t_rows = h // TILE_SIZE
    t_cols = w // TILE_SIZE
    T = np.zeros((h, w), dtype=np.float32)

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


# ── EVENT GENERATOR ─────────────────────────────────────────
def generate_events(diff, threshold_map):
    event_map = np.zeros((*diff.shape, 3), dtype=np.uint8)
    on_mask   = diff >  threshold_map
    off_mask  = diff < -threshold_map
    event_map[on_mask]  = [255, 0, 0]   # BLUE = ON
    event_map[off_mask] = [0, 0, 255]   # RED  = OFF
    return event_map, int(np.sum(on_mask)), int(np.sum(off_mask))


# ── RESULT SUMMARY PRINTER ──────────────────────────────────
def print_summary(total_f, total_a):
    if total_f == 0 and total_a == 0:
        print("Static scene — zero events in both pipelines")
    elif total_f > total_a:
        pct = (total_f - total_a) / max(total_f, 1) * 100
        print(f"Fixed:{total_f:6d} | Adaptive:{total_a:6d} | Noise reduction: {pct:.1f}%")
    else:
        pct = (total_a - total_f) / max(total_a, 1) * 100
        print(f"Fixed:{total_f:6d} | Adaptive:{total_a:6d} | Sensitivity gain: {pct:.1f}%")


# ── PRE-ALLOCATE FIXED THRESHOLD MAP ────────────────────────
fixed_map = np.full((480, 640), FIXED_THRESH, dtype=np.float32)


# ── CAPTURE FIRST FRAME ─────────────────────────────────────
ret, frame = cap.read()
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
h, w = gray.shape
gray = gray[:h - h % TILE_SIZE, :w - w % TILE_SIZE]
frame_prev  = gray.astype(np.int32)
frame_count = 0


# ── MAIN LOOP ───────────────────────────────────────────────
print("Running... Press Q to quit")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = gray[:h - h % TILE_SIZE, :w - w % TILE_SIZE]

    frame_t = gray.astype(np.int32)
    diff    = frame_t - frame_prev

    # ── PIPELINE A: Fixed threshold ──────────────────────────
    ev_fixed, on_f, off_f = generate_events(diff, fixed_map)

    # ── PIPELINE B: Adaptive threshold (physics) ─────────────
    T_map = compute_threshold_map_physics(gray)
    ev_adapt, on_a, off_a = generate_events(diff, T_map)

    # ── DIAGNOSTIC every 30 frames ───────────────────────────
    if frame_count % 30 == 0:
        t_min  = float(T_map.min())
        t_max  = float(T_map.max())
        status = ">>> CROSSOVER ACTIVE — noise reduction possible <<<" \
                 if t_max > FIXED_THRESH else \
                 f"need brighter tiles (T_max={t_max:.1f} < FIXED={FIXED_THRESH})"
        print(f"  [DIAG frame {frame_count}] "
              f"pixel max={int(gray.max())}  mean={np.mean(gray):.1f} | "
              f"T_adaptive: {t_min:.1f}–{t_max:.1f} | {status}")

    # ── OVERLAY ───────────────────────────────────────────────
    frame_bgr     = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay_fixed = cv2.addWeighted(frame_bgr, 0.5, ev_fixed, 0.5, 0)
    overlay_adapt = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)

    # Labels — pipeline name
    cv2.putText(overlay_fixed, f'FIXED={FIXED_THRESH}',
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(overlay_adapt, f'ADAPTIVE k={K}',
                (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    # ON count (blue)
    cv2.putText(overlay_fixed, f'ON:{on_f}',
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 1, cv2.LINE_AA)
    cv2.putText(overlay_adapt, f'ON:{on_a}',
                (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 1, cv2.LINE_AA)
    # OFF count (red)
    cv2.putText(overlay_fixed, f'OFF:{off_f}',
                (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(overlay_adapt, f'OFF:{off_a}',
                (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)

    combined = np.hstack([overlay_fixed, overlay_adapt])
    cv2.imshow("LEFT: Fixed | RIGHT: Physics FTSECF", combined)

    print_summary(on_f + off_f, on_a + off_a)

    frame_prev = frame_t
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Phase 3 complete.")