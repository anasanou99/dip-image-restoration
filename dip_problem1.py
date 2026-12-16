"""
Digital Image Processing - Course project, Problem 1
Noise removal and motion-blur restoration.

Usage: python dip_problem1.py <data_dir> <out_dir>
Each step reads its own input file from data/ (no step uses another step's output).
"""
import sys, os, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "out"
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- PSNR rules
def psnr_uint8(test, ref):
    """uint8 step vs uint8 original, every pixel, MSE in float."""
    assert test.dtype == np.uint8 and ref.dtype == np.uint8
    mse = np.mean((test.astype(np.float64) - ref.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def psnr_float(test, ref):
    """float64 step clipped to [0,255] vs float64 original; no rounding to uint8."""
    test = np.clip(test.astype(np.float64), 0, 255)
    mse = np.mean((test - ref.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / mse)


def save_gray(img, name, title=None):
    """Save a picture for the report (float images are clipped to [0,255] for display only)."""
    disp = np.clip(img, 0, 255).astype(np.float64)
    plt.figure(figsize=(4, 4), dpi=150)
    plt.imshow(disp, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    plt.axis("off")
    if title:
        plt.title(title, fontsize=9)
    plt.tight_layout(pad=0.1)
    plt.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close()


# ---------------------------------------------------------------- the three filters
def run_filters(noisy):
    """Averaging, Gaussian and median filters, 3x3 and 5x5. All outputs stay uint8."""
    res = {}
    for k in (3, 5):
        res[f"{k}x{k} averaging"] = cv2.blur(noisy, (k, k), borderType=cv2.BORDER_REFLECT)
        sigma = 0.8 if k == 3 else 1.1          # = OpenCV default sigma for these sizes
        res[f"{k}x{k} Gaussian (sigma={sigma})"] = cv2.GaussianBlur(
            noisy, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)
        res[f"{k}x{k} median"] = cv2.medianBlur(noisy, k)
    return res


results = {"rows": [], "all_filters": {}}
camera_png = cv2.imread(os.path.join(DATA, "camera.png"), cv2.IMREAD_GRAYSCALE)   # uint8 reference
camera_npy = np.load(os.path.join(DATA, "camera.npy"))                            # float64 reference

# ================================================================ Step 1
gauss = cv2.imread(os.path.join(DATA, "camera_gauss.png"), cv2.IMREAD_GRAYSCALE)
f1 = run_filters(gauss)
scores1 = {k: psnr_uint8(v, camera_png) for k, v in f1.items()}
results["all_filters"]["step1"] = {k: round(v, 2) for k, v in scores1.items()}
results["noisy_psnr_step1"] = round(psnr_uint8(gauss, camera_png), 2)
best1 = max(scores1, key=scores1.get)
rej1 = "5x5 median"            # rejected example shown in the report
save_gray(gauss, "s1_input.png")
save_gray(f1[best1], "s1_chosen.png")
save_gray(f1[rej1], "s1_rejected.png")
results["step1"] = {"chosen": best1, "rejected": rej1}
results["rows"].append(["camera_gauss.png", "Step 1", best1, "PSNR", round(scores1[best1], 2)])

# ================================================================ Step 2
sp = cv2.imread(os.path.join(DATA, "camera_sp.png"), cv2.IMREAD_GRAYSCALE)
f2 = run_filters(sp)
scores2 = {k: psnr_uint8(v, camera_png) for k, v in f2.items()}
results["all_filters"]["step2"] = {k: round(v, 2) for k, v in scores2.items()}
results["noisy_psnr_step2"] = round(psnr_uint8(sp, camera_png), 2)
best2 = max(scores2, key=scores2.get)
rej2 = best1                    # the step-1 winner, rejected here
save_gray(sp, "s2_input.png")
save_gray(f2[best2], "s2_chosen.png")
save_gray(f2[rej2], "s2_rejected.png")
results["step2"] = {"chosen": best2, "rejected": rej2}
results["rows"].append(["camera_sp.png", "Step 2", best2, "PSNR", round(scores2[best2], 2)])

# sky close-ups (top-left sky) for the Process discussion
sky = (slice(10, 110), slice(10, 110))
for tag, img in [("noisy", sp), ("chosen", f2[best2]), ("rejected", f2[rej2])]:
    save_gray(img[sky], f"s2_sky_{tag}.png")


# ================================================================ Steps 3-4: Figure 2
def blur_otf(shape, length=9):
    """H = DFT of the 9-pixel horizontal average, h(0,0..8) = 1/9 (zero-padded to image size)."""
    h = np.zeros(shape)
    h[0, :length] = 1.0 / length
    return np.fft.fft2(h)


def restore(g, H, K):
    """Figure 2:  F_hat = G * conj(H) / (|H|^2 + K)."""
    G = np.fft.fft2(g)
    F_hat = G * np.conj(H) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(F_hat))           # float64, not rounded


# ---------------------------------------------------------------- Step 3
blur = np.load(os.path.join(DATA, "camera_blur.npy"))
H = blur_otf(blur.shape, 9)
# check that H really is the blur in the data: H applied to camera.npy gives camera_blur.npy
check = np.real(np.fft.ifft2(np.fft.fft2(camera_npy) * H))
results["H_check_maxabs"] = float(np.abs(check - blur).max())
results["min_abs_H"] = float(np.abs(H).min())
rec3 = restore(blur, H, 0.0)
results["blur_psnr_step3"] = round(psnr_float(blur, camera_npy), 2)
p3 = psnr_float(rec3, camera_npy)
save_gray(blur, "s3_input.png")
save_gray(rec3, "s3_restored.png")
tri = (slice(300, 512), slice(170, 400))      # tripod region
save_gray(blur[tri], "s3_tripod_before.png")
save_gray(rec3[tri], "s3_tripod_after.png")
results["rows"].append(["camera_blur.npy", "Step 3", "Figure 2, K = 0", "PSNR", round(p3, 2)])

# ---------------------------------------------------------------- Step 4
bn = np.load(os.path.join(DATA, "camera_blur_noise.npy"))
results["blur_noise_psnr_step4"] = round(psnr_float(bn, camera_npy), 2)
face = (slice(40, 200), slice(180, 340))      # face + camera region, same for every K
save_gray(bn, "s4_input.png")
save_gray(bn[face], "s4_crop_input.png")
Ks = [0, 0.01, 0.03, 0.05, 0.1]
p4 = {}
for K in Ks:
    r = restore(bn, H, K)
    p4[K] = psnr_float(r, camera_npy)
    save_gray(r, f"s4_K{K}.png")
    save_gray(r[face], f"s4_crop_K{K}.png")
    results["rows"].append(["camera_blur_noise.npy", "Step 4", f"Figure 2, K = {K}", "PSNR", round(p4[K], 2)])
results["step4_bestK"] = max(p4, key=p4.get)

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
