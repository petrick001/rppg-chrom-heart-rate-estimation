# Yannick Benezeth - yannick.benezeth@u-bourgogne.fr
# M1 Vibot - Univ Bourgogne

import os
import time
import numpy as np
from scipy.io import savemat, loadmat
from scipy import signal
import matplotlib.pyplot as plt

from utils import load_ppg


def normalize_signal(x):
    """
    Normalize signal:
    1. Convert to float
    2. Remove NaN values
    3. Remove mean
    4. Divide by standard deviation
    """
    x = np.asarray(x).astype(float)
    x = np.nan_to_num(x)

    x = x - np.mean(x)

    std = np.std(x)
    if std > 1e-9:
        x = x / std

    return x


def save_figure(fig, out_folder, filename):
    """
    Save figures automatically inside:
    out_folder/results_figures/
    """
    results_folder = os.path.join(out_folder, "results_figures")
    os.makedirs(results_folder, exist_ok=True)

    save_path = os.path.join(results_folder, filename)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved figure: {save_path}")


def bandpass_filter(x, fs, low_cut=0.7, high_cut=4.0, order=3):
    """
    Bandpass filter for heart-rate frequency range.
    0.7 Hz = 42 bpm
    4.0 Hz = 240 bpm
    """
    nyquist = fs / 2.0

    if high_cut >= nyquist:
        high_cut = nyquist * 0.95
        print(f"Warning: high_cut adjusted to {high_cut:.2f} Hz because Fs is low.")

    low = low_cut / nyquist
    high = high_cut / nyquist

    b, a = signal.butter(order, [low, high], btype="bandpass")
    y = signal.filtfilt(b, a, x)

    return y


def get_pulse_signal_from_traces(vid_folder, out_folder, verbose):
    print(f"Call get_pulse_signal_from_trace:")
    print(f"  VIDFOLDER: {vid_folder}")
    print(f"  OUTFOLDER: {out_folder}")
    print(f"  VERBOSE: {verbose}")
    print("-" * 20)

    start_time_func = time.time()

    
    # Choose method here:
    # "GREEN"     = Green channel only
    # "G_MINUS_R" = Green minus Red
    # "CHROM"     = Chrominance-based method from De Haan paper
    

    method = "CHROM"

    mat_file_name = "rgbTraces.mat"
    pulse_out_file_name = "pulseTrace.mat"

    
    # Load Ground Truth PPG
    

    gt_trace, gt_hr, gt_time = load_ppg(vid_folder)

    
    # Load RGB Traces
    

    in_mat_path = os.path.join(out_folder, mat_file_name)

    if not os.path.isfile(in_mat_path):
        print(f"Error: RGB trace file not found: {in_mat_path}")
        return

    mat_data = loadmat(in_mat_path)
    rgb_traces = mat_data["rgbTraces"]

    print(f"Loaded rgbTraces with shape: {rgb_traces.shape}")

    # Expected format:
    # row 0 = Red
    # row 1 = Green
    # row 2 = Blue
    # row 3 = Time
    raw_red = rgb_traces[0, :].astype(float)
    raw_green = rgb_traces[1, :].astype(float)
    raw_blue = rgb_traces[2, :].astype(float)
    time_trace = rgb_traces[3, :].squeeze()

    raw_red = np.nan_to_num(raw_red)
    raw_green = np.nan_to_num(raw_green)
    raw_blue = np.nan_to_num(raw_blue)

    
    # Fix timeTrace
    

    mean_dt = np.mean(np.diff(time_trace))

    if mean_dt > 10:
        print("timeTrace looks like milliseconds. Converting to seconds...")
        time_trace = time_trace / 1000.0

    elif mean_dt >= 0.9:
        video_fps = 30.0
        print("timeTrace looks like frame numbers. Converting to seconds...")
        time_trace = time_trace / video_fps

    else:
        print("timeTrace already looks like seconds.")

    if len(time_trace) <= 1:
        print("Error: timeTrace is too short.")
        return

    fs = 1.0 / np.mean(np.diff(time_trace))
    print(f"Detected Fs inside pulse function: {fs:.2f} Hz")

    
    # Step 1: Normalize RGB traces
    # Paper equation (2): Cn = C / mean(C)
    # Then we remove mean and divide by standard deviation.
    

    mean_red = np.mean(raw_red)
    mean_green = np.mean(raw_green)
    mean_blue = np.mean(raw_blue)

    red_norm = raw_red / mean_red
    green_norm = raw_green / mean_green
    blue_norm = raw_blue / mean_blue

    red_norm = normalize_signal(red_norm)
    green_norm = normalize_signal(green_norm)
    blue_norm = normalize_signal(blue_norm)

    
    # Step 2: Bandpass each normalized RGB channel
    

    red_f = bandpass_filter(red_norm, fs)
    green_f = bandpass_filter(green_norm, fs)
    blue_f = bandpass_filter(blue_norm, fs)

    
    # Step 3: Choose rPPG method
    

    x_chrom = None
    y_chrom = None
    alpha = None

    if method == "GREEN":
        print("Using method: GREEN channel")

        pulse_raw = green_norm
        pulse_trace = green_f

    elif method == "G_MINUS_R":
        print("Using method: G - R")

        pulse_raw = green_norm - red_norm
        pulse_raw = normalize_signal(pulse_raw)
        pulse_trace = bandpass_filter(pulse_raw, fs)

    elif method == "CHROM":
        print("Using method: CHROM")

        # CHROM from De Haan paper:
        # X = 3R - 2G
        # Y = 1.5R + G - 1.5B
        # alpha = std(X) / std(Y)
        # S = X - alpha * Y

        x_chrom = 3.0 * red_f - 2.0 * green_f
        y_chrom = 1.5 * red_f + green_f - 1.5 * blue_f

        std_y = np.std(y_chrom)

        if std_y > 1e-9:
            alpha = np.std(x_chrom) / std_y
        else:
            alpha = 1.0

        pulse_trace = x_chrom - alpha * y_chrom
        pulse_trace = normalize_signal(pulse_trace)

        pulse_raw = pulse_trace.copy()

        print(f"CHROM alpha: {alpha:.4f}")

    else:
        print(f"Unknown method: {method}")
        return

    # Final normalization
    pulse_trace = normalize_signal(pulse_trace)

   
    # Visualization + automatic saving
    

    # --- Figure 1: Raw RGB traces like professor's plot ---
    fig1 = plt.figure(figsize=(12, 6))

    plt.plot(time_trace, raw_red, label="Red")
    plt.plot(time_trace, raw_green, label="Green")
    plt.plot(time_trace, raw_blue, label="Blue")

    plt.title("Raw RGB Traces")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Pixel value")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_figure(fig1, out_folder, "01_raw_rgb_traces.png")

    if verbose >= 1:
        plt.show()
    else:
        plt.close(fig1)

    # --- Figure 2: Full processing steps ---
    fig2 = plt.figure(figsize=(12, 10))

    plt.subplot(4, 1, 1)
    plt.plot(time_trace, raw_red, label="Red")
    plt.plot(time_trace, raw_green, label="Green")
    plt.plot(time_trace, raw_blue, label="Blue")
    plt.title("Before: Raw RGB Traces")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Pixel value")
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 2)
    plt.plot(time_trace, red_norm, label="Red normalized")
    plt.plot(time_trace, green_norm, label="Green normalized")
    plt.plot(time_trace, blue_norm, label="Blue normalized")
    plt.title("After Normalization: RGB")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Normalized value")
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 3)

    if method == "CHROM":
        plt.plot(time_trace, x_chrom, label="X chrom")
        plt.plot(time_trace, y_chrom, label="Y chrom")
        plt.title("CHROM Signals: X and Y")
    else:
        plt.plot(time_trace, pulse_raw, label=f"{method} raw pulse")
        plt.title(f"Pulse Signal Before Final Filtering: {method}")

    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

    plt.subplot(4, 1, 4)
    plt.plot(time_trace, pulse_trace, label=f"Filtered rPPG Pulse - {method}")
    plt.title(f"Final rPPG Pulse Signal using {method}")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    save_figure(fig2, out_folder, "02_chrom_processing_steps.png")

    if verbose >= 1:
        plt.show()
    else:
        plt.close(fig2)

    
    # Save Results to pulseTrace.mat
    

    pulse_out_path = os.path.join(out_folder, pulse_out_file_name)

    save_dict = {
        "pulseTrace": pulse_trace,
        "timeTrace": time_trace,
        "rawRed": raw_red,
        "rawGreen": raw_green,
        "rawBlue": raw_blue,
        "redNorm": red_norm,
        "greenNorm": green_norm,
        "blueNorm": blue_norm,
        "redFiltered": red_f,
        "greenFiltered": green_f,
        "blueFiltered": blue_f,
        "pulseRaw": pulse_raw,
        "method": method,
        "fs": fs,
    }

    if method == "CHROM":
        save_dict["xChrom"] = x_chrom
        save_dict["yChrom"] = y_chrom
        save_dict["alpha"] = alpha

    try:
        savemat(pulse_out_path, save_dict)
        print(f"\nSaved pulse trace to: {pulse_out_path}")

    except Exception as e:
        print(f"\nError saving {pulse_out_file_name}: {e}")

    end_time_func = time.time()

    print(
        f"get_pulse_signal_from_trace done in "
        f"{round(end_time_func - start_time_func)} seconds"
    )