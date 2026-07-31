import cv2
import numpy as np
from color_matcher import ColorMatcher
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import time

def test_mkl_lut():
    # Create dummy images
    src = np.random.randint(0, 256, (360, 640, 3), dtype=np.uint8)
    ref = np.random.randint(0, 256, (360, 640, 3), dtype=np.uint8)

    t0 = time.time()
    cm = ColorMatcher()
    dst = cm.transfer(src=src, ref=ref, method='mkl')
    t1 = time.time()
    print(f"MKL Transfer took {t1-t0:.2f}s")

    # Sample pixels
    src_flat = src[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    dst_flat = dst[::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0

    poly = PolynomialFeatures(degree=2)
    src_poly = poly.fit_transform(src_flat)
    
    models = []
    for ch in range(3):
        reg = LinearRegression().fit(src_poly, dst_flat[:, ch])
        models.append(reg)

    t2 = time.time()
    print(f"Poly fitting took {t2-t1:.2f}s")

    # Evaluate on LUT grid
    n = 33
    steps = np.linspace(0, 1.0, n).astype(np.float32)
    r_grid = np.tile(steps, n * n)
    g_grid = np.tile(np.repeat(steps, n), n)
    b_grid = np.repeat(steps, n * n)
    bgr_array = np.stack([b_grid, g_grid, r_grid], axis=1) # (35937, 3)

    flat_poly = poly.transform(bgr_array)
    out = np.stack([m.predict(flat_poly) for m in models], axis=1)
    
    lut = np.clip(out, 0, 1.0)
    
    t3 = time.time()
    print(f"LUT generation took {t3-t2:.2f}s")
    print("Done!")

if __name__ == "__main__":
    test_mkl_lut()
