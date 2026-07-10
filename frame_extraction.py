import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def extract_frames(video_path, num_frames=5):
    """
    Extracts `num_frames` evenly-spaced grayscale frames from a video.

    Uses sequential reading instead of cap.set(CAP_PROP_POS_FRAMES, idx),
    because seeking by frame index is unreliable on many compressed
    video files (CAP_PROP_FRAME_COUNT can be wrong, and seeking often
    snaps to the nearest keyframe instead of the exact requested frame).
    """
    video_path = os.path.abspath(video_path)
    print(f"Trying to open video: {video_path}")
    print(f"Exists: {os.path.exists(video_path)}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.open(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    # --- Pass 1: count frames by actually reading through the video ---
    total_frames = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        total_frames += 1
    cap.release()

    print(f"Actual readable frame count: {total_frames}")
    if total_frames == 0:
        raise IOError("No frames could be read from this video.")

    frame_indices = set(np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist())
    print(f"Target frame indices: {sorted(frame_indices)}")

    # --- Pass 2: re-open and collect only the target frames sequentially ---
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    while len(frames) < len(frame_indices):
        ret, frame = cap.read()
        if not ret:
            break
        if idx in frame_indices:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(gray)
        idx += 1
    cap.release()

    return frames


def high_freq_energy_ratio(img, low_freq_radius_fraction=0.15):
    """
    Fraction of spectral energy lying outside a central low-frequency disk.
    Higher value => more high-frequency (noise-like) content.
    """
    img_float = np.float32(img) / 255.0
    F = np.fft.fft2(img_float)
    Fshift = np.fft.fftshift(F)
    magnitude = np.abs(Fshift)

    M, N = img.shape
    cy, cx = M // 2, N // 2
    Y, X = np.ogrid[:M, :N]
    D = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)

    radius = low_freq_radius_fraction * min(M, N)
    low_freq_mask = D <= radius

    total_energy = np.sum(magnitude ** 2)
    high_freq_energy = np.sum((magnitude[~low_freq_mask]) ** 2)

    return high_freq_energy / total_energy


def local_std_mean(img, patch_size=8):
    """
    Average local standard deviation across small patches.
    Higher value in supposedly flat regions => more noise.
    """
    M, N = img.shape
    stds = []
    for y in range(0, M - patch_size, patch_size):
        for x in range(0, N - patch_size, patch_size):
            patch = img[y:y + patch_size, x:x + patch_size]
            stds.append(np.std(patch))
    return np.mean(stds)


def laplacian_variance(img):
    """
    Variance of the Laplacian - picks up both edges and noise.
    """
    lap = cv2.Laplacian(img, cv2.CV_64F)
    return lap.var()


def compute_frame_metrics(frames):
    results = []
    for i, img in enumerate(frames):
        metrics = {
            'frame_index': i,
            'high_freq_ratio': high_freq_energy_ratio(img),
            'local_std_mean': local_std_mean(img),
            'laplacian_var': laplacian_variance(img),
            'global_std': np.std(img),
            'mean_brightness': np.mean(img),
        }
        results.append(metrics)
    return results


def print_metrics_table(results):
    header = f"{'Frame':<7}{'HF Ratio':<12}{'LocalStd':<12}{'LapVar':<12}{'GlobalStd':<12}{'MeanBright':<12}"
    print(header)
    print('-' * len(header))
    for r in results:
        print(f"{r['frame_index']:<7}{r['high_freq_ratio']:<12.4f}{r['local_std_mean']:<12.3f}"
              f"{r['laplacian_var']:<12.2f}{r['global_std']:<12.3f}{r['mean_brightness']:<12.2f}")


def plot_metrics(results, output_name="frame_selection_metrics.png"):
    frame_idx = [r['frame_index'] for r in results]
    hf_ratio = [r['high_freq_ratio'] for r in results]
    local_std = [r['local_std_mean'] for r in results]
    lap_var = [r['laplacian_var'] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].bar(frame_idx, hf_ratio, color='steelblue')
    axes[0].set_title('High-frequency energy ratio')
    axes[0].set_xlabel('Frame index')

    axes[1].bar(frame_idx, local_std, color='darkorange')
    axes[1].set_title('Mean local std deviation')
    axes[1].set_xlabel('Frame index')

    axes[2].bar(frame_idx, lap_var, color='seagreen')
    axes[2].set_title('Laplacian variance')
    axes[2].set_xlabel('Frame index')

    plt.tight_layout()
    plt.savefig(output_name, dpi=150, bbox_inches='tight')
    print(f"Saved metric comparison chart to {output_name}")


if __name__ == "__main__":
    video_path = r"C:\Users\yohar\OneDrive - University of Sri Jayewardenepura, Faculty of Engineering\SEM5\SP\Assignment test\test_video.mp4"

    frames = extract_frames(video_path, num_frames=20)
    print("Number of frames extracted:", len(frames))

    fig, axes = plt.subplots(1, len(frames), figsize=(15, 3))
    for i, f in enumerate(frames):
        axes[i].imshow(f, cmap='gray')
        axes[i].set_title(f"Frame {i+1}")
        axes[i].axis('off')
    plt.tight_layout()
    plt.savefig("frame_extraction_output.png", dpi=150, bbox_inches='tight')
    print("Saved to frame_extraction_output.png")

    results = compute_frame_metrics(frames)
    print_metrics_table(results)
    plot_metrics(results)

    best_frame_idx = max(results, key=lambda r: r['high_freq_ratio'])['frame_index']
    print(f"\nSuggested noisiest frame (by high-frequency energy ratio): frame {best_frame_idx}")