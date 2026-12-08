import cv2
import numpy as np
import time

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
TILE_SIZE    = 32       
K            = 2        # Sensitivity: 2-sigma above noise floor
CAMERA_INDEX = 0        # 0 = default cam
FIXED_THRESH = 30       

TILE_ROWS = 480 // TILE_SIZE   # 15
TILE_COLS = 640 // TILE_SIZE   # 20

# ── CAMERA SETUP ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


def get_clean_frame(cap, count=10):
    """Captures and averages frames to reduce temporal jitter for calibration."""
    frames = []
    for _ in range(count):
        ret, f = cap.read()
        if ret:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    return np.mean(frames, axis=0)

# ── AUTO-CALIBRATION PHASE ──────────────────────────────────────────────────
print("\n--- AUTO-CALIBRATION START ---")
print("Warming up camera...")
for _ in range(20): cap.read()

input("1. COVER LENS COMPLETELY (Dark Frame) and press Enter...")
dark_frame = get_clean_frame(cap)
READ_NOISE = np.std(dark_frame)
print(f"   Measured READ_NOISE: {READ_NOISE:.3f}")

input("2. POINT AT A BRIGHT, FLAT SURFACE (e.g., white screen/wall) and press Enter...")
bright_frame = get_clean_frame(cap)
mean_bright  = np.mean(bright_frame)
var_bright   = np.var(bright_frame)

# Solve: Total_Var = Read_Var + (Shot_Coeff * Mean)
SHOT_COEFF = max(0.001, (var_bright - READ_NOISE**2) / max(mean_bright, 1))
print(f"   Measured SHOT_COEFF: {SHOT_COEFF:.4f}")
print("--- CALIBRATION COMPLETE ---\n")

# ── CORE FUNCTIONS ──────────────────────────────────────────────────────────
def compute_threshold_map_vectorized(gray_frame):
    tiles = gray_frame.reshape(TILE_ROWS, TILE_SIZE, TILE_COLS, TILE_SIZE)
    tile_means = tiles.mean(axis=(1, 3))

    # Noise Model: T = k * sqrt(read_noise^2 + shot_coeff * mean)
    noise   = np.sqrt(READ_NOISE**2 + SHOT_COEFF * tile_means)
    T_tiles = K * noise                                     

    T_full = np.repeat(np.repeat(T_tiles, TILE_SIZE, axis=0), 
                       TILE_SIZE, axis=1).astype(np.float32)
    return T_full

def generate_events(diff, threshold_map):
    event_map = np.zeros((*diff.shape, 3), dtype=np.uint8)
    on_mask   = diff >  threshold_map   
    off_mask  = diff < -threshold_map   
    event_map[on_mask]  = [255, 0,   0] # Blue = ON
    event_map[off_mask] = [0,   0, 255] # Red = OFF
    return event_map, int(np.sum(on_mask)), int(np.sum(off_mask))

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
fixed_map = np.full((480, 640), FIXED_THRESH, dtype=np.float32)
ret, frame = cap.read()
frame_prev = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[:480, :640].astype(np.int32)

print("Running. Press 'Q' to quit.")

while True:
    t_start = time.time()
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[:480, :640]
    frame_t = gray.astype(np.int32)
    diff = frame_t - frame_prev

    # Process Pipelines
    T_map = compute_threshold_map_vectorized(gray)
    ev_adapt, on_a, off_a = generate_events(diff, T_map)
    ev_fixed, on_f, off_f = generate_events(diff, fixed_map)

    # Visualization
    frame_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    res_fixed = cv2.addWeighted(frame_bgr, 0.5, ev_fixed, 0.5, 0)
    res_adapt = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)
    
    cv2.putText(res_adapt, f"ADAPTIVE (Calibrated) ON:{on_a} OFF:{off_a}", (10, 20), 0, 0.5, (0,255,0), 1)
    cv2.putText(res_fixed, f"FIXED ({FIXED_THRESH}) ON:{on_f} OFF:{off_f}", (10, 20), 0, 0.5, (0,255,255), 1)

    combined = np.hstack([res_fixed, res_adapt])
    cv2.imshow("Noise Model Comparison", combined)

    frame_prev = frame_t
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
