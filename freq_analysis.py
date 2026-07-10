import os

import cv2
import numpy as np


def compute_spectrum(img):
    img_float = np.float32(img) / 255.0
    F = np.fft.fft2(img_float)
    Fshift = np.fft.fftshift(F)
    magnitude_spectrum = np.log(1 + np.abs(Fshift))
    return Fshift, magnitude_spectrum


def prepare_display_image(img, title):
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (320, 240))
    cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def build_comparison_montage(frames, spectra):
    # Arrange images in rows with up to 10 panels per row
    panels_per_row = 10
    panel_w, panel_h = 320, 240

    # prepare all panels
    frame_panels = [cv2.resize(prepare_display_image(f, f"Frame {i+1}"), (panel_w, panel_h)) for i, f in enumerate(frames)]
    spectrum_panels = [cv2.resize(prepare_display_image(np.abs(s), f"Spectrum {i+1}"), (panel_w, panel_h)) for i, s in enumerate(spectra)]

    # compute number of rows needed
    n = len(frame_panels)
    rows = int(np.ceil(n / panels_per_row)) if n > 0 else 0

    rows_combined = []
    for r in range(rows):
        start = r * panels_per_row
        end = min(start + panels_per_row, n)
        # slice panels for this row
        fr = frame_panels[start:end]
        sp = spectrum_panels[start:end]

        # pad if last row is short
        if len(fr) < panels_per_row:
            pad_count = panels_per_row - len(fr)
            black_panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
            fr += [black_panel] * pad_count
            sp += [black_panel] * pad_count

        row_frames = np.hstack(fr)
        row_spectra = np.hstack(sp)
        rows_combined.append((row_frames, row_spectra))

    # header width equals panels_per_row * panel width
    header = np.zeros((40, panels_per_row * panel_w, 3), dtype=np.uint8)
    cv2.putText(header, "Top rows = original frames | Bottom rows = Fourier magnitude spectra", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # stack all row pairs vertically: header, then for each row: frames row then spectra row
    stack = [header]
    for rf, rs in rows_combined:
        stack.append(rf)
        stack.append(rs)

    montage = np.vstack(stack) if len(stack) > 0 else header
    return montage


if __name__ == "__main__":
    from frame_extraction import extract_frames

    video_path = r"C:\Users\yohar\OneDrive - University of Sri Jayewardenepura, Faculty of Engineering\SEM5\SP\Assignment test\test_video.mp4"

    frames = extract_frames(video_path, num_frames=20)
    print("Number of frames extracted:", len(frames))

    spectra = [compute_spectrum(frame)[1] for frame in frames]
    montage = build_comparison_montage(frames, spectra)

    output_path = os.path.join(os.path.dirname(__file__), "frame_spectrum_comparison.png")
    cv2.imwrite(output_path, montage)
    print(f"Saved comparison montage to: {output_path}")

    try:
        cv2.imshow("Frame vs Spectrum Comparison", montage)
        cv2.waitKey(0)
    except KeyboardInterrupt:
        print("Interrupted by user; closing OpenCV windows.")
    except cv2.error:
        print("OpenCV GUI not available; montage saved to disk.")
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass