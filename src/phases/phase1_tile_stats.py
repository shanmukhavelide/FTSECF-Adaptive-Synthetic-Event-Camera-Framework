# Frame threshold synthesis event capture fusion

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

TILE_SIZE = 32
K = 2
CAMERA_INDEX = 0

cap = cv2.VideoCapture(CAMERA_INDEX,cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera warming up...")
for _ in range(30):
    cap.read()
print("Done.")

ret, frame = cap.read()
cap.release()

if not ret:
    print("Camera not found.")
    exit()

gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# ── Crop to exact tile multiple
h, w = gray.shape
tile_rows = h // TILE_SIZE
tile_cols = w // TILE_SIZE
gray = gray[:tile_rows * TILE_SIZE, :tile_cols * TILE_SIZE]

print(f"Frame: {gray.shape} | Tile grid: {tile_rows}×{tile_cols} = {tile_rows*tile_cols} tiles")

# ── Tile Statistics Engine
threshold_map = np.zeros((tile_rows, tile_cols), dtype=np.float32)
mean_map      = np.zeros((tile_rows, tile_cols), dtype=np.float32)
std_map       = np.zeros((tile_rows, tile_cols), dtype=np.float32)

for i in range(tile_rows):
    for j in range(tile_cols):
        # Extract tile
        tile = gray[i*TILE_SIZE:(i+1)*TILE_SIZE,
                    j*TILE_SIZE:(j+1)*TILE_SIZE]
        
        # Compute statistics
        mu    = np.mean(tile)
        sigma = np.std(tile)
        
        # Store
        mean_map[i, j]      = mu
        std_map[i, j]       = sigma
        threshold_map[i, j] = mu + K * sigma

print(f"Threshold map — Min: {threshold_map.min():.1f}, Max: {threshold_map.max():.1f}")
print(f"Mean map      — Min: {mean_map.min():.1f},      Max: {mean_map.max():.1f}")

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('FTSECF — Phase 1: Tile Statistics Engine', fontsize=14)

# Original grayscale frame
axes[0].imshow(gray, cmap='gray')
axes[0].set_title('Original Frame (Grayscale)')
axes[0].axis('off')

# Mean intensity map
im1 = axes[1].imshow(mean_map, cmap='hot', interpolation='nearest')
axes[1].set_title('Mean Intensity per Tile')
axes[1].axis('off')
plt.colorbar(im1, ax=axes[1])

# Adaptive threshold map — your key output
im2 = axes[2].imshow(threshold_map, cmap='hot', interpolation='nearest')
axes[2].set_title(f'Adaptive Threshold Map (k={K})')
axes[2].axis('off')
plt.colorbar(im2, ax=axes[2])

os.makedirs(os.path.join('results', 'figures'), exist_ok=True)
output_path = os.path.join('results', 'figures', 'phase1_tile_statistics.png')
plt.tight_layout()
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved: {output_path}")
plt.show()