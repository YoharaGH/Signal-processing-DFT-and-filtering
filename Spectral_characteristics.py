import cv2
import numpy as np
import matplotlib.pyplot as plt


def radial_average_power(img):
    """
    Compute the azimuthally (radially) averaged power spectrum.
    Returns radii (0 to max) and the mean power at each radius.
    """
    img_float = np.float32(img) / 255.0
    F = np.fft.fft2(img_float)
    Fshift = np.fft.fftshift(F)
    power = np.abs(Fshift) ** 2

    M, N = img.shape
    cy, cx = M // 2, N // 2 
    Y, X = np.indices((M, N))
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)

    max_r = R.max()
    radial_sum = np.bincount(R.ravel(), weights=power.ravel(), minlength=max_r + 1)
    radial_count = np.bincount(R.ravel(), minlength=max_r + 1)
    radial_mean = radial_sum / np.maximum(radial_count, 1)

    return np.arange(max_r + 1), radial_mean


def band_energy_breakdown(img, bands=((0, 0.1), (0.1, 0.3), (0.3, 1.0))):
    """
    Percentage of total spectral energy in low / mid / high frequency bands.
    bands are given as fractions of the max radius (0 to 1).
    """
    img_float = np.float32(img) / 255.0
    F = np.fft.fft2(img_float)
    Fshift = np.fft.fftshift(F)
    power = np.abs(Fshift) ** 2

    M, N = img.shape
    cy, cx = M // 2, N // 2
    Y, X = np.indices((M, N))
    R = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = R.max()

    total_energy = power.sum()
    breakdown = []
    for (lo_frac, hi_frac) in bands:
        lo, hi = lo_frac * max_r, hi_frac * max_r
        mask = (R >= lo) & (R < hi)
        band_energy = power[mask].sum()
        breakdown.append(100 * band_energy / total_energy)

    return breakdown


def plot_radial_spectrum(img, output_name="radial_spectrum_analysis.png"):
    radii, power = radial_average_power(img)
    power_db = 10 * np.log10(power + 1e-10)  # log scale, avoid log(0)

    breakdown = band_energy_breakdown(img)
    labels = ['Low freq\n(0-10%)', 'Mid freq\n(10-30%)', 'High freq\n(30-100%)']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(radii, power_db, color='darkred', linewidth=1.5)
    axes[0].set_title('Radially averaged power spectrum')
    axes[0].set_xlabel('Frequency radius (pixels from center)')
    axes[0].set_ylabel('Power (dB)')
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(0, radii.max())

    axes[1].bar(labels, breakdown, color=['#2a78d6', '#eda100', '#e34948'])
    axes[1].set_title('Energy distribution by frequency band')
    axes[1].set_xlabel('Frequency band')
    axes[1].set_ylabel('% of total spectral energy')
    axes[1].set_ylim(0, max(breakdown) * 1.25)
    for i, v in enumerate(breakdown):
        axes[1].text(i, v + max(breakdown) * 0.03, f"{v:.1f}%", ha='center')

    # Overall figure title for clarity
    fig.suptitle('Spectral characteristics: radial spectrum and band energy', fontsize=14)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_name, dpi=150, bbox_inches='tight')
    print(f"Saved to {output_name}")

    print("\nEnergy breakdown:")
    for lbl, val in zip(labels, breakdown):
        print(f"  {lbl.replace(chr(10), ' ')}: {val:.2f}%")


if __name__ == "__main__":
    from frame_extraction import extract_frames

    video_path = r"C:\Users\yohar\OneDrive - University of Sri Jayewardenepura, Faculty of Engineering\SEM5\SP\Assignment test\test_video.mp4"

    frames = extract_frames(video_path, num_frames=20)
    img = frames[11] #chosen frame for analysis

    plot_radial_spectrum(img)