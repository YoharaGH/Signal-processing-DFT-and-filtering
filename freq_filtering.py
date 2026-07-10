import math
import os

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core FFT helpers (unchanged from the original pipeline)
# ---------------------------------------------------------------------------

def make_distance_grid(shape):
    m, n = shape
    y = np.arange(m).reshape(m, 1)
    x = np.arange(n).reshape(1, n)
    return np.sqrt((x - n / 2) ** 2 + (y - m / 2) ** 2)


def compute_spectrum(img):
    img_float = img.astype(np.float32) / 255.0
    f = np.fft.fft2(img_float)
    f_shift = np.fft.fftshift(f)
    magnitude_spectrum = np.log(1 + np.abs(f_shift))
    return f_shift, magnitude_spectrum


def radial_average_power(img):
    f_shift, _ = compute_spectrum(img)
    power = np.abs(f_shift) ** 2

    m, n = img.shape
    cy, cx = m // 2, n // 2
    y, x = np.indices((m, n))
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)

    max_r = int(radius.max())
    radial_sum = np.bincount(radius.ravel(), weights=power.ravel(), minlength=max_r + 1)
    radial_count = np.bincount(radius.ravel(), minlength=max_r + 1)
    radial_mean = radial_sum / np.maximum(radial_count, 1)
    return np.arange(max_r + 1), radial_mean


def suggest_cutoff(img, flatten_threshold_db_per_10px=0.5):
    radii, power = radial_average_power(img)
    power_db = 10 * np.log10(power + 1e-10)
    window = 10
    for i in range(window, len(power_db) - window):
        slope = power_db[i - window] - power_db[i]
        if slope < flatten_threshold_db_per_10px:
            return float(radii[i])
    return float(radii[len(radii) // 3])


# ---------------------------------------------------------------------------
# Filter designs: low-pass, Gaussian low-pass, band-pass, notch
# ---------------------------------------------------------------------------

def build_ideal_lowpass(shape, cutoff):
    """Brick-wall low-pass: passes all frequencies within radius `cutoff`."""
    d = make_distance_grid(shape)
    return (d <= cutoff).astype(np.float32)


def build_gaussian_lowpass(shape, cutoff):
    """Smooth low-pass: Gaussian roll-off, avoids ringing artifacts."""
    d = make_distance_grid(shape)
    return np.exp(-(d ** 2) / (2 * (cutoff ** 2))).astype(np.float32)


def build_gaussian_bandpass(shape, low_cutoff, high_cutoff):
    """Passes an annulus of frequencies between low_cutoff and high_cutoff."""
    d = make_distance_grid(shape)
    center = (low_cutoff + high_cutoff) / 2.0
    width = max((high_cutoff - low_cutoff) / 2.0, 1e-3)
    return np.exp(-((d - center) ** 2) / (2 * (width ** 2))).astype(np.float32)


def build_notch_filter(shape, notch_radius, width):
    """Rejects a narrow ring of frequencies at `notch_radius` (e.g. periodic noise)."""
    d = make_distance_grid(shape)
    return (1.0 - np.exp(-((d - notch_radius) ** 2) / (2 * (width ** 2)))).astype(np.float32)


def apply_filter(f_shift, h):
    g = f_shift * h
    filtered_img = np.real(np.fft.ifft2(np.fft.ifftshift(g)))
    return g, filtered_img


# ---------------------------------------------------------------------------
# Display / montage helpers
# ---------------------------------------------------------------------------

def to_display_image(img, title, width=320, height=240, is_spectrum=False):
    if is_spectrum:
        data = np.log1p(np.abs(img).astype(np.float32))
    else:
        data = img.astype(np.float32)

    low = np.percentile(data, 1)
    high = np.percentile(data, 99)
    if high <= low:
        high = low + 1.0
    data = np.clip((data - low) / (high - low), 0, 1)
    data = np.uint8(data * 255)

    if len(data.shape) == 2:
        if not is_spectrum:
            data = cv2.equalizeHist(data)
        data = cv2.cvtColor(data, cv2.COLOR_GRAY2BGR)

    img = cv2.resize(data, (width, height))
    cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def build_filter_montage(original, f_shift, header_text, labeled_filters):
    """
    labeled_filters: list of (label, h) tuples.
    Produces: [Original | filtered_1 | filtered_2 | ...] with spectrum row below each.
    """
    original_spectrum = np.abs(f_shift)
    panels = []

    orig_spatial = to_display_image(original, "Original", is_spectrum=False)
    orig_spectrum_img = to_display_image(original_spectrum, "Original spectrum", is_spectrum=True)
    panels.append(np.vstack([orig_spatial, orig_spectrum_img]))

    for label, h in labeled_filters:
        _, filtered_img = apply_filter(f_shift, h)
        filtered_spectrum = np.abs(f_shift * h)

        top = to_display_image(filtered_img, label, is_spectrum=False)
        bottom = to_display_image(filtered_spectrum, f"Spectrum: {label}", is_spectrum=True)
        panels.append(np.vstack([top, bottom]))

    montage_width = panels[0].shape[1] * len(panels)
    header = np.zeros((40, montage_width, 3), dtype=np.uint8)
    cv2.putText(header, header_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack(panels)])


def mse(original, filtered):
    diff = original.astype(np.float32) - filtered.astype(np.float32)
    return float(np.mean(diff ** 2))


def psnr(original, filtered, max_val=255.0):
    error = mse(original, filtered)
    if error == 0:
        return float('inf')
    return 20.0 * math.log10(max_val / math.sqrt(error))


def ssim(original, filtered, data_range=255.0, C1=6.5025, C2=58.5225):
    original = original.astype(np.float32)
    filtered = filtered.astype(np.float32)

    mu_x = cv2.GaussianBlur(original, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(filtered, (11, 11), 1.5)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = cv2.GaussianBlur(original * original, (11, 11), 1.5) - mu_x_sq
    sigma_y_sq = cv2.GaussianBlur(filtered * filtered, (11, 11), 1.5) - mu_y_sq
    sigma_xy = cv2.GaussianBlur(original * filtered, (11, 11), 1.5) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x_sq + mu_y_sq + C1) * (sigma_x_sq + sigma_y_sq + C2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def summarize_result(original, filtered, label=""):
    error = mse(original, filtered)
    ratio = psnr(original, filtered)
    sim = ssim(original, filtered)
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}MSE: {error:.2f} | PSNR: {ratio:.2f} dB | SSIM: {sim:.4f}"
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from frame_extraction import extract_frames

    video_path = r"C:\Users\yohar\OneDrive - University of Sri Jayewardenepura, Faculty of Engineering\SEM5\SP\Assignment test\test_video.mp4"

    frames = extract_frames(video_path, num_frames=5)
    img = frames[2]

    f_shift, _ = compute_spectrum(img)
    suggested_cutoff = suggest_cutoff(img)
    match_c = 56.0
    print(f"Using fixed cutoff radius: {match_c:.0f}")

    output_dir = os.path.dirname(__file__)

    cross_filters = [
        ("Ideal LPF", build_ideal_lowpass(img.shape, match_c)),
        ("Gaussian LPF", build_gaussian_lowpass(img.shape, match_c)),
        ("Band-pass", build_gaussian_bandpass(img.shape, max(1.0, match_c * 0.5), match_c * 1.5)),
        ("Notch", build_notch_filter(img.shape, match_c, match_c * 0.15)),
    ]
    cross_montage = build_filter_montage(
        img, f_shift, f"Filter comparison at cutoff={match_c:.0f}", cross_filters
    )
    cv2.imwrite(os.path.join(output_dir, "filter_comparison_radius_56.png"), cross_montage)

    for label, h in cross_filters:
        _, filtered = apply_filter(f_shift, h)
        summarize_result(img, filtered, label)

    print("\nSaved outputs:")
    print(" - filter_comparison_radius_56.png (all filter types at radius 56)")