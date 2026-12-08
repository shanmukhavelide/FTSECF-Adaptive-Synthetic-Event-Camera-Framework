import cv2
import numpy as np
import time
import os

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
TILE_SIZE        = 32
K                = 3
CAMERA_INDEX     = 0
FIXED_THRESH     = 30
READ_NOISE       = 1.0
SHOT_COEFF       = 0.5

TILE_ROWS = 480 // TILE_SIZE   # 15
TILE_COLS = 640 // TILE_SIZE   # 20

CAPTURE_SECONDS  = 20        # Total recording duration
CHANGE_THRESHOLD = 0.05      # 5% of pixels must change to keep frame
                             # 0.05 × 480 × 640 = 15360 pixels minimum

# ── OUTPUT FOLDER ─────────────────────────────────────────────────────────────
OUTPUT_FOLDER = os.path.join("results", "captured_frames")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
print(f"Frames with change will be saved to: {OUTPUT_FOLDER}/")

# ── CAMERA SETUP ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera warming up...")
for _ in range(30):
    cap.read()
print(f"Done. Recording for {CAPTURE_SECONDS} seconds...")
print(f"Change threshold: {CHANGE_THRESHOLD*100:.1f}% of pixels")
print("──────────────────────────────────────────")

# ── VECTORIZED THRESHOLD MAP ──────────────────────────────────────────────────
def compute_threshold_map_vectorized(gray_frame):
    tiles      = gray_frame.reshape(TILE_ROWS, TILE_SIZE, TILE_COLS, TILE_SIZE)
    tile_means = tiles.mean(axis=(1, 3))
    noise      = np.sqrt(READ_NOISE**2 + SHOT_COEFF * tile_means)
    T_tiles    = K * noise
    T_full     = np.repeat(
                     np.repeat(T_tiles, TILE_SIZE, axis=0),
                     TILE_SIZE, axis=1
                 ).astype(np.float32)
    return T_full

# ── EVENT GENERATOR ───────────────────────────────────────────────────────────
def generate_events(diff, threshold_map):
    event_map = np.zeros((*diff.shape, 3), dtype=np.uint8)
    on_mask   = diff >  threshold_map
    off_mask  = diff < -threshold_map
    event_map[on_mask]  = [255, 0,   0]   # BLUE  = ON
    event_map[off_mask] = [0,   0, 255]   # RED   = OFF
    return event_map, int(np.sum(on_mask)), int(np.sum(off_mask))

# ── PRE-ALLOCATE ──────────────────────────────────────────────────────────────
fixed_map  = np.full((480, 640), FIXED_THRESH, dtype=np.float32)
total_pixels = TILE_ROWS * TILE_SIZE * TILE_COLS * TILE_SIZE   # 307200

# ── CAPTURE FIRST FRAME ───────────────────────────────────────────────────────
ret, frame = cap.read()
gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
gray       = gray[:TILE_ROWS * TILE_SIZE, :TILE_COLS * TILE_SIZE]
frame_prev = gray.astype(np.int32)

# ── SESSION COUNTERS ──────────────────────────────────────────────────────────
frame_count   = 0
saved_count   = 0
fps_history   = []
start_time    = time.time()

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
while True:
    elapsed = time.time() - start_time

    # Stop after CAPTURE_SECONDS
    if elapsed >= CAPTURE_SECONDS:
        print(f"\nCapture complete — {CAPTURE_SECONDS}s elapsed.")
        break

    t_start = time.time()

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Lost camera feed.")
        break

    # ── PREPROCESS ────────────────────────────────────────────────────────────
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray    = gray[:TILE_ROWS * TILE_SIZE, :TILE_COLS * TILE_SIZE]
    frame_t = gray.astype(np.int32)
    diff    = frame_t - frame_prev

    # ── PIPELINES ─────────────────────────────────────────────────────────────
    ev_fixed, on_f, off_f  = generate_events(diff, fixed_map)
    T_map                   = compute_threshold_map_vectorized(gray)
    ev_adapt, on_a, off_a  = generate_events(diff, T_map)

    total_fixed   = on_f + off_f
    total_adapt   = on_a + off_a

    # ── CHANGE DETECTION — 0.5% PIXEL THRESHOLD ───────────────────────────────
    # Use adaptive event count as the change signal
    change_fraction = total_adapt / total_pixels

    if change_fraction >= CHANGE_THRESHOLD:
        # ── BUILD ANNOTATED FRAME FOR SAVING ──────────────────────────────────
        frame_bgr     = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        overlay_fixed = cv2.addWeighted(frame_bgr, 0.5, ev_fixed, 0.5, 0)
        overlay_adapt = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)

        # Regime detection label
        if total_fixed > total_adapt:
            pct   = (total_fixed - total_adapt) / max(total_fixed, 1) * 100
            label = f"NOISE REDUCTION: {pct:.1f}%"
            color = (0, 255, 0)     # green
        else:
            pct   = (total_adapt - total_fixed) / max(total_adapt, 1) * 100
            label = f"SENSITIVITY GAIN: {pct:.1f}%"
            color = (0, 255, 255)   # yellow

        fps = 1.0 / max(time.time() - t_start, 1e-6)

        # Annotations on fixed panel
        cv2.putText(overlay_fixed,
                    f"FIXED={FIXED_THRESH} | Events:{total_fixed}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Annotations on adaptive panel
        cv2.putText(overlay_adapt,
                    f"ADAPTIVE k={K} | Events:{total_adapt}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        # Combined display
        combined = np.hstack([overlay_fixed, overlay_adapt])

        # Bottom bar: regime + metadata
        cv2.putText(combined, label,
                    (10, combined.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(combined,
                    f"t={elapsed:.1f}s | FPS:{fps:.1f} | Change:{change_fraction*100:.2f}% | Frame#{frame_count}",
                    (10, combined.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Save
        filename = os.path.join(
            OUTPUT_FOLDER,
            f"frame_{saved_count:04d}_t{elapsed:.1f}s_chg{change_fraction*100:.2f}pct.png"
        )
        cv2.imwrite(filename, combined)
        saved_count += 1

        print(f"  [t={elapsed:5.1f}s | f#{frame_count:4d}] SAVED #{saved_count:3d} | "
              f"Fixed:{total_fixed:5d} | Adaptive:{total_adapt:5d} | "
              f"Change:{change_fraction*100:.2f}% | {label}")
    else:
        # Static frame — print dot so you know it's running
        print(f"  [t={elapsed:5.1f}s | f#{frame_count:4d}] static "
              f"(change={change_fraction*100:.3f}% < {CHANGE_THRESHOLD*100:.1f}%)", end="\r")

    # ── LIVE PREVIEW (lightweight — just adaptive overlay) ────────────────────
    frame_bgr     = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay_adapt = cv2.addWeighted(frame_bgr, 0.5, ev_adapt, 0.5, 0)
    time_left     = CAPTURE_SECONDS - elapsed
    cv2.putText(overlay_adapt,
                f"Recording... {time_left:.0f}s left | Saved: {saved_count}",
                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(overlay_adapt,
                f"Change: {change_fraction*100:.3f}% (threshold: {CHANGE_THRESHOLD*100:.1f}%)",
                (5, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    cv2.imshow("FTSECF Phase 4 — Live Preview (Q to stop early)", overlay_adapt)

    fps_history.append(1.0 / max(time.time() - t_start, 1e-6))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("\nStopped early by user.")
        break

    frame_prev   = frame_t
    frame_count += 1

# ── SESSION SUMMARY ───────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()

total_time = time.time() - start_time

print(f"\n── SESSION SUMMARY ───────────────────────────────")
print(f"   Duration          : {total_time:.1f}s")
print(f"   Total frames      : {frame_count}")
print(f"   Frames saved      : {saved_count}")
print(f"   Frames discarded  : {frame_count - saved_count}")
if frame_count > 0:
    kept_pct = saved_count / frame_count * 100
    disc_pct = 100 - kept_pct
    print(f"   Data reduction    : {disc_pct:.1f}%  ({frame_count-saved_count} static frames discarded)")
    print(f"   Frames kept       : {kept_pct:.1f}%")
if fps_history:
    print(f"   Avg FPS           : {np.mean(fps_history):.1f}")
print(f"   Output folder     : {OUTPUT_FOLDER}/")
print(f"──────────────────────────────────────────────────")
print(f"\nOpen '{OUTPUT_FOLDER}/' to view saved frames.")
print(f"Filenames include timestamp and change% for easy sorting.")