# Yannick Benezeth - yannick.benezeth@u-bourgogne.fr
# M1 Vibot - Univ Bourgogne

import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import os
import time
import csv

from scipy import signal
from utils import load_ppg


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


def estimate_hr_fft(sig, fs_signal):
    """
    Estimate heart rate from one signal window using FFT.
    Uses zero-padding for smoother frequency resolution.
    Returns HR in bpm.
    """

    sig = np.asarray(sig).astype(float)

    if len(sig) < 2 or np.isnan(fs_signal):
        return np.nan

    sig = np.nan_to_num(sig)
    sig = sig - np.mean(sig)

    if np.std(sig) < 1e-9:
        return np.nan

    # Normalize
    sig = sig / np.std(sig)

    # Windowing to reduce FFT leakage
    win = np.hamming(len(sig))
    sig_win = sig * win

    # Zero-padding gives smoother HR values
    nfft = 8192

    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_signal)
    spectrum = np.abs(np.fft.rfft(sig_win, n=nfft))

    # Heart-rate search range for after-exercise video
    # 1.3 Hz = 78 bpm
    # 2.8 Hz = 168 bpm
    min_freq = 1.3
    max_freq = 2.8

    valid = (freqs >= min_freq) & (freqs <= max_freq)

    if not np.any(valid):
        return np.nan

    valid_freqs = freqs[valid]
    valid_spectrum = spectrum[valid]

    peak_idx = np.argmax(valid_spectrum)
    peak_freq = valid_freqs[peak_idx]

    hr_bpm = peak_freq * 60.0
    return hr_bpm


def smooth_hr(x, window_size=5):
    """
    Smooth HR values using a moving average.
    This reduces the staircase/blocky FFT output.
    """

    x = np.asarray(x, dtype=float)

    if len(x) < window_size:
        return x

    y = x.copy()
    half = window_size // 2

    for i in range(len(x)):
        start = max(0, i - half)
        end = min(len(x), i + half + 1)
        y[i] = np.nanmean(x[start:end])

    return y


def save_hr_csv(out_folder, valid_time, hr_sensor, hr_ppg, hr_rppg):
    """
    Save HR values into CSV.
    """

    results_folder = os.path.join(out_folder, "results_figures")
    os.makedirs(results_folder, exist_ok=True)

    csv_path = os.path.join(results_folder, "hr_results.csv")

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_sec", "hr_sensor_gt", "hr_ppg_fft", "hr_rppg_fft"])

        for t, hs, hp, hr in zip(valid_time, hr_sensor, hr_ppg, hr_rppg):
            writer.writerow([t, hs, hp, hr])

    print(f"Saved HR CSV: {csv_path}")


def plot_welch_spectrum(sig, fs, out_folder, filename, title):
    """
    Plot the global pulse spectrum / Welch periodogram.
    """

    sig = np.asarray(sig).astype(float)
    sig = np.nan_to_num(sig)
    sig = sig - np.mean(sig)

    if np.std(sig) > 1e-9:
        sig = sig / np.std(sig)

    freqs, power = signal.welch(
        sig,
        fs=fs,
        nperseg=min(512, len(sig)),
        noverlap=min(256, max(0, len(sig) // 2))
    )

    bpm = freqs * 60.0

    # Keep physiological HR range
    valid = (bpm >= 40) & (bpm <= 240)

    fig = plt.figure(figsize=(10, 5))
    plt.plot(bpm[valid], power[valid])

    # Mark highest peak
    if np.any(valid):
        peak_idx = np.argmax(power[valid])
        peak_bpm = bpm[valid][peak_idx]
        peak_power = power[valid][peak_idx]
        plt.plot(
            peak_bpm,
            peak_power,
            "ro",
            label=f"Peak = {peak_bpm:.1f} bpm"
        )

    plt.title(title)
    plt.xlabel("Heart Rate (bpm)")
    plt.ylabel("Power")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_figure(fig, out_folder, filename)


def plot_better_spectrogram(pulse_trace, fs, out_folder):
    """
    Plot a clearer rPPG spectrogram in BPM.
    """

    pulse_trace = np.asarray(pulse_trace).astype(float)
    pulse_trace = np.nan_to_num(pulse_trace)
    pulse_trace = pulse_trace - np.mean(pulse_trace)

    if np.std(pulse_trace) > 1e-9:
        pulse_trace = pulse_trace / np.std(pulse_trace)

    freqs, times, zxx = signal.stft(
        pulse_trace,
        fs=fs,
        window="hann",
        nperseg=512,
        noverlap=450,
        boundary=None
    )

    bpm = freqs * 60.0
    power_db = 20 * np.log10(np.abs(zxx) + 1e-8)

    valid = (bpm >= 40) & (bpm <= 240)

    fig = plt.figure(figsize=(12, 6))

    plt.pcolormesh(
        times,
        bpm[valid],
        power_db[valid, :],
        shading="gouraud"
    )

    plt.title("Clear rPPG Spectrogram")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Heart Rate / Frequency (bpm)")
    plt.ylim([40, 240])
    plt.colorbar(label="Power (dB)")
    plt.tight_layout()

    save_figure(fig, out_folder, "09_better_rppg_spectrogram.png")


def get_hr_from_pulse(vid_folder, out_folder, win_length_sec, verbose):
    print(f"Call get_hr_from_pulse:")
    print(f"  VIDFOLDER: {vid_folder}")
    print(f"  WINLENGTHSEC: {win_length_sec}")
    print(f"  VERBOSE: {verbose}")
    print("-" * 20)

    start_time_proc = time.time()

    step_sec = 1.0
    mat_file_name = "pulseTrace.mat"
    pulse_file = os.path.join(out_folder, mat_file_name)

    if not os.path.isfile(pulse_file):
        print(f"Error: Input file not found at '{pulse_file}'")
        return [], []

    # Load rPPG pulse trace
    mat_data = scipy.io.loadmat(pulse_file)
    pulse_trace = mat_data["pulseTrace"].squeeze()
    time_trace = mat_data["timeTrace"].squeeze()

    print("Processing...")

    if len(time_trace) <= 1:
        print("Error: timeTrace is too short.")
        return [], []

    # Load PPG ground truth
    gt_trace, gt_hr, gt_time = load_ppg(vid_folder)

    if len(gt_trace) == 0 or len(gt_time) == 0:
        print("Error: Ground truth PPG signal is empty.")
        return [], []

    # Sampling frequency of rPPG
    fs = 1.0 / np.mean(np.diff(time_trace))
    print(f"Detected Fs: {fs:.2f} Hz")

    # Sampling frequency of PPG
    fs_ppg_full = 1.0 / np.mean(np.diff(gt_time))

    # Save global pulse spectra
    plot_welch_spectrum(
        pulse_trace,
        fs,
        out_folder,
        "07_rppg_fft_spectrum.png",
        "rPPG Pulse Spectrum / Welch Periodogram"
    )

    plot_welch_spectrum(
        gt_trace,
        fs_ppg_full,
        out_folder,
        "08_ppg_fft_spectrum.png",
        "PPG Sensor Pulse Spectrum / Welch Periodogram"
    )

    # Save clear spectrogram
    plot_better_spectrogram(pulse_trace, fs, out_folder)

    # Sliding window parameters
    win_length = int(round(win_length_sec * fs))
    step = int(round(step_sec * fs))
    half_win = win_length // 2

    window_indices = range(half_win, len(time_trace) - half_win, step)

    time_list = []
    hr_ppg = []
    hr_rppg = []
    hr_sensor = []

    for i in window_indices:
        start_idx = max(0, i - half_win)
        end_idx = min(len(time_trace), i + half_win)

        if end_idx - start_idx < win_length:
            continue

        start_time = time_trace[start_idx]
        end_time = time_trace[end_idx - 1]
        crt_time = (start_time + end_time) / 2.0

        # Remove unstable filter edges
        if crt_time < 10 or crt_time > time_trace[-1] - 5:
            continue

        crt_pulse_win = pulse_trace[start_idx:end_idx]

        # Matching PPG window
        start_idx_gt = np.argmin(np.abs(gt_time - start_time))
        end_idx_gt = np.argmin(np.abs(gt_time - end_time))

        if start_idx_gt >= end_idx_gt:
            continue

        crt_ppg_win = gt_trace[start_idx_gt:end_idx_gt + 1]
        crt_time_ppg_win = gt_time[start_idx_gt:end_idx_gt + 1]

        if len(crt_time_ppg_win) <= 1:
            continue

        fs_ppg = 1.0 / np.mean(np.diff(crt_time_ppg_win))

        # Estimate HR using FFT
        hr_rppg_current = estimate_hr_fft(crt_pulse_win, fs)
        hr_ppg_current = estimate_hr_fft(crt_ppg_win, fs_ppg)

        # Sensor HR ground truth
        sensor_time_idx = np.argmin(np.abs(gt_time - crt_time))
        hr_sensor_current = gt_hr[sensor_time_idx]

        time_list.append(crt_time)
        hr_rppg.append(hr_rppg_current)
        hr_ppg.append(hr_ppg_current)
        hr_sensor.append(hr_sensor_current)

    print("\nProcessing finished.")

    # Convert to arrays
    valid_time = np.array(time_list)
    hr_sensor = np.array(hr_sensor, dtype=float)
    hr_ppg = np.array(hr_ppg, dtype=float)
    hr_rppg = np.array(hr_rppg, dtype=float)

    # Smooth HR curves
    hr_ppg = smooth_hr(hr_ppg, window_size=5)
    hr_rppg = smooth_hr(hr_rppg, window_size=5)

    # Save CSV
    save_hr_csv(out_folder, valid_time, hr_sensor, hr_ppg, hr_rppg)

    # MAE calculation
    if len(hr_sensor) > 0:
        mask_ppg = ~np.isnan(hr_sensor) & ~np.isnan(hr_ppg)
        mask_rppg = ~np.isnan(hr_sensor) & ~np.isnan(hr_rppg)

        if np.any(mask_ppg):
            mae_ppg = np.mean(np.abs(hr_sensor[mask_ppg] - hr_ppg[mask_ppg]))
            print(f"MAE PPG vs Sensor: {mae_ppg:.2f} bpm")

        if np.any(mask_rppg):
            mae_rppg = np.mean(np.abs(hr_sensor[mask_rppg] - hr_rppg[mask_rppg]))
            print(f"MAE rPPG vs Sensor: {mae_rppg:.2f} bpm")

    
    # 1. Professor/lab-style HR comparison plot
    

    fig_lab = plt.figure(figsize=(8, 5))
    ax_lab = fig_lab.add_subplot(111)
    ax_lab.grid(True, alpha=0.3)

    if len(valid_time) == len(hr_ppg):
        mask_ppg = ~np.isnan(hr_ppg)
        ax_lab.plot(
            valid_time[mask_ppg],
            hr_ppg[mask_ppg],
            "g-*",
            linewidth=1.5,
            markersize=4,
            label="HR PPG"
        )

    if len(valid_time) == len(hr_rppg):
        mask_rppg = ~np.isnan(hr_rppg)
        ax_lab.plot(
            valid_time[mask_rppg],
            hr_rppg[mask_rppg],
            "r-*",
            linewidth=1.5,
            markersize=4,
            label="HR remote PPG"
        )

    ax_lab.set_title("raw results HR estimation", fontweight="bold")
    ax_lab.set_xlabel("Time (second)")
    ax_lab.set_ylabel("Heart Rate (bpm)")
    ax_lab.set_xlim([0, 120])
    ax_lab.set_ylim([40, 160])
    ax_lab.legend()

    plt.tight_layout()
    save_figure(fig_lab, out_folder, "03_hr_comparison_lab_style.png")

    if verbose >= 1:
        plt.show()
    else:
        plt.close(fig_lab)

    
    # 2. Full HR comparison plot with sensor ground truth
    

    fig_hr = plt.figure(figsize=(12, 6))
    ax = fig_hr.add_subplot(111)
    ax.grid(True)

    if len(valid_time) == len(hr_sensor):
        mask_sensor = ~np.isnan(hr_sensor)
        ax.plot(
            valid_time[mask_sensor],
            hr_sensor[mask_sensor],
            "b-*",
            label="HR Sensor (GT)"
        )

    if len(valid_time) == len(hr_ppg):
        mask_ppg = ~np.isnan(hr_ppg)
        ax.plot(
            valid_time[mask_ppg],
            hr_ppg[mask_ppg],
            "g-*",
            label="HR PPG (Spectral)"
        )

    if len(valid_time) == len(hr_rppg):
        mask_rppg = ~np.isnan(hr_rppg)
        ax.plot(
            valid_time[mask_rppg],
            hr_rppg[mask_rppg],
            "c-o",
            alpha=0.7,
            label="HR rPPG CHROM"
        )

    ax.set_title("Heart Rate Results")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Heart Rate (bpm)")
    ax.set_ylim([40, 210])
    ax.legend()

    plt.tight_layout()
    save_figure(fig_hr, out_folder, "03_hr_comparison.png")

    if verbose >= 1:
        plt.show()
    else:
        plt.close(fig_hr)

    
    # 3. Error Histogram
    

    mask_error = ~np.isnan(hr_sensor) & ~np.isnan(hr_rppg)
    errors = hr_rppg[mask_error] - hr_sensor[mask_error]

    if len(errors) > 0:
        fig_hist = plt.figure(figsize=(10, 5))

        plt.hist(errors, bins=15, edgecolor="black")
        plt.axvline(
            np.mean(errors),
            linestyle="--",
            label=f"Mean error = {np.mean(errors):.2f} bpm"
        )

        plt.title("Histogram of rPPG HR Error")
        plt.xlabel("Error: HR rPPG - HR Sensor (bpm)")
        plt.ylabel("Number of windows")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_figure(fig_hist, out_folder, "04_error_histogram.png")

        if verbose >= 1:
            plt.show()
        else:
            plt.close(fig_hist)

    
    # 4. Bland-Altman Plot
    

    if len(errors) > 0:
        mean_values = (hr_sensor[mask_error] + hr_rppg[mask_error]) / 2.0
        diff_values = hr_rppg[mask_error] - hr_sensor[mask_error]

        mean_diff = np.mean(diff_values)
        std_diff = np.std(diff_values)

        upper_limit = mean_diff + 1.96 * std_diff
        lower_limit = mean_diff - 1.96 * std_diff

        fig_ba = plt.figure(figsize=(10, 6))

        plt.scatter(mean_values, diff_values)
        plt.axhline(
            mean_diff,
            linestyle="--",
            label=f"Mean diff = {mean_diff:.2f}"
        )
        plt.axhline(
            upper_limit,
            linestyle="--",
            label=f"+1.96 SD = {upper_limit:.2f}"
        )
        plt.axhline(
            lower_limit,
            linestyle="--",
            label=f"-1.96 SD = {lower_limit:.2f}"
        )

        plt.title("Bland-Altman Plot: rPPG vs Sensor HR")
        plt.xlabel("Mean of rPPG and Sensor HR (bpm)")
        plt.ylabel("Difference: rPPG - Sensor HR (bpm)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_figure(fig_ba, out_folder, "05_bland_altman.png")

        if verbose >= 1:
            plt.show()
        else:
            plt.close(fig_ba)

    
    # 5. Error over time
    

    if len(errors) > 0:
        fig_error_time = plt.figure(figsize=(12, 5))

        plt.plot(
            valid_time[mask_error],
            errors,
            "m-o",
            label="rPPG error"
        )
        plt.axhline(0, linestyle="--", label="Zero error")
        plt.axhline(
            np.mean(errors),
            linestyle="--",
            label=f"Mean error = {np.mean(errors):.2f} bpm"
        )

        plt.title("rPPG HR Error Over Time")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Error: rPPG - Sensor HR (bpm)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        save_figure(fig_error_time, out_folder, "10_error_over_time.png")

        if verbose >= 1:
            plt.show()
        else:
            plt.close(fig_error_time)

    end_time_proc = time.time()
    print(f"Processing done in {round(end_time_proc - start_time_proc)} seconds.")

    return hr_ppg, hr_rppg