from river.drift import ADWIN
import numpy as np

drift_detector = ADWIN()
heart_rate_stream = np.random.normal(70, 2, 100)

# Simulate lifestyle change (concept drift)
heart_rate_stream[50:] += 20

for i, rate in enumerate(heart_rate_stream):
    drift_detector.update(rate)

    # ✅ Correct attribute in latest River
    if drift_detector.drift_detected:
        print(f"⚠ Drift detected at index {i}")
        break
