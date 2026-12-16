# Image Noise Removal & Motion-Blur Restoration 📷

Digital Image Processing course project (Problem 1), written in **Python** with **NumPy** and **OpenCV**.

The goal: clean up noisy and blurred versions of the classic *cameraman* image, and measure the quality with **PSNR**.

## Results

| Step | Problem | Method chosen | PSNR (dB) |
|------|---------|---------------|-----------|
| 1 | Gaussian noise | 3×3 Gaussian filter (σ = 0.8) | 22.41 → **28.03** |
| 2 | Salt & pepper noise | 3×3 median filter | 17.81 → **30.15** |
| 3 | Motion blur (9 px) | Inverse filter in the frequency domain | 21.32 → **283.2** (exact) |
| 4 | Motion blur + noise | Wiener-style filter, K = 0.03 | 21.24 → **26.36** |

### Salt & pepper noise → median filter

| Noisy | Restored |
|-------|----------|
| ![](figures/s2_input.png) | ![](figures/s2_chosen.png) |

### Motion blur → frequency-domain restoration

| Blurred | Restored |
|---------|----------|
| ![](figures/s3_input.png) | ![](figures/s3_restored.png) |

### Blur + noise → Wiener-style filter (K = 0.03)

| Blurred + noisy | Restored |
|-----------------|----------|
| ![](figures/s4_input.png) | ![](figures/s4_K0.03.png) |

## How it works

- **Steps 1–2:** try averaging, Gaussian and median filters (3×3 and 5×5) and keep the one with the best PSNR. Median wins on salt & pepper noise because it ignores outlier pixels.
- **Step 3:** build the blur's transfer function `H` (a 9-pixel horizontal average) with the FFT, then divide it out: `F = G·conj(H) / |H|²`.
- **Step 4:** with noise, plain inverse filtering explodes (PSNR 7.5 dB), so a constant `K` is added: `F = G·conj(H) / (|H|² + K)`. Testing K ∈ {0, 0.01, 0.03, 0.05, 0.1} gives the best result at **K = 0.03**.

## Run it

```bash
pip install numpy opencv-python matplotlib
python dip_problem1.py data out
```

`data/` must contain `camera.png`, `camera.npy` and the noisy / blurred inputs from the course.
