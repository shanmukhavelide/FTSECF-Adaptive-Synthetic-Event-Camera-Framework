# Frame threshold synthesis event capture fusion

import cv2
import numpy as np

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera warming up...")
for _ in range(30):
    cap.read()
print("Done. Capturing frame...")

ret, frame = cap.read()

if not ret:
    print("Camera not found. Try VideoCapture(1)")
else:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    print(f"Frame captured successfully")
    print(f"Shape: {gray.shape}")
    print(f"dtype: {gray.dtype}")
    print(f"Min pixel: {gray.min()}, Max pixel: {gray.max()}")
    cv2.imshow("First Frame - FTSECF", gray)
    cv2.waitKey(3000)
 
cap.release()
cv2.destroyAllWindows()