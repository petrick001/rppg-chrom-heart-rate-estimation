# Remote Photoplethysmography (rPPG) Heart Rate Estimation using CHROM

This project implements a remote photoplethysmography (rPPG) pipeline for heart-rate estimation from video.

I completed the lab code by extracting RGB traces from a face region, generating a remote PPG pulse signal, estimating heart rate using FFT, and comparing the result with the contact PPG ground truth.

The project also implements the CHROM method from the chrominance-based rPPG approach.

---

## Project Objective

The objective of this lab is to estimate heart rate from a video using remote photoplethysmography.

I implemented the following steps:

1. Extract RGB traces from the tracked face region.
2. Normalize the RGB signals.
3. Apply bandpass filtering.
4. Implement the CHROM method.
5. Estimate heart rate using FFT in a sliding window.
6. Compare contact PPG heart rate with remote PPG heart rate.
7. Save all result figures automatically.

---

## Method Overview

The full pipeline is:

```text
Video
  ↓
Face detection and tracking
  ↓
RGB trace extraction
  ↓
RGB normalization
  ↓
CHROM pulse extraction
  ↓
Bandpass filtering
  ↓
FFT-based heart-rate estimation
  ↓
Evaluation and result plots
```

---

## RGB Trace Extraction

The file `get_trace_from_vid_file.py` extracts the average RGB values from the face region in each video frame.

The extracted RGB traces are saved as:

```text
after-exercise/rgbTraces.mat
```

This file contains the red, green, blue traces and the time information.

---

## rPPG Pulse Signal Extraction

The file `get_pulse_signal_from_traces.py` loads the RGB traces and extracts the remote PPG pulse signal.

I used the CHROM method as the main rPPG method.

First, the RGB channels are normalized:

```text
Rn = R / mean(R)
Gn = G / mean(G)
Bn = B / mean(B)
```

Then two chrominance signals are created:

```text
X = 3R - 2G
Y = 1.5R + G - 1.5B
```

The alpha value is calculated using:

```text
alpha = std(X) / std(Y)
```

The final remote PPG signal is:

```text
S = X - alphaY
```

The final rPPG pulse signal is saved as:

```text
after-exercise/pulseTrace.mat
```

---

## Heart Rate Estimation

The file `get_hr_from_pulse.py` estimates heart rate from both:

- the contact PPG signal,
- the remote PPG signal from the video.

I used FFT inside a sliding window.

The heart-rate search range used in this project is:

```text
1.3 Hz to 2.8 Hz
```

This corresponds to:

```text
78 bpm to 168 bpm
```

I also used zero-padding in the FFT to make the heart-rate curve smoother.

The final HR curves are smoothed with a small moving average filter.

---

## Evaluation

The remote PPG result is evaluated using:

- Mean Absolute Error (MAE)
- HR comparison plot
- Error histogram
- Bland-Altman plot
- rPPG spectrum
- PPG spectrum
- rPPG spectrogram
- Error over time
- Simple SNR comparison

All result figures are saved automatically in:

```text
after-exercise/results_figures/
```

---

## Results

For the provided `after-exercise` video, the CHROM method produced a remote PPG heart-rate curve that follows the contact PPG heart-rate curve well.

The final result was approximately:

```text
MAE PPG vs Sensor  ≈ 4.89 bpm
MAE rPPG vs Sensor ≈ 4.70 bpm
```

The remote PPG curve follows the expected decreasing heart-rate trend after exercise.

---

## Important Output Figures

The project automatically saves these output files:

```text
01_raw_rgb_traces.png
02_chrom_processing_steps.png
03_hr_comparison.png
03_hr_comparison_lab_style.png
04_error_histogram.png
05_bland_altman.png
06_rppg_spectrogram.png
07_rppg_fft_spectrum.png
08_ppg_fft_spectrum.png
09_better_rppg_spectrogram.png
10_error_over_time.png
11_simple_snr_comparison.png
hr_results.csv
```

The most important lab-style result figure is:

```text
03_hr_comparison_lab_style.png
```

It shows:

```text
Green = HR PPG
Red   = HR remote PPG
```

---

## Project Structure

```text
RPPG_Lab/
│
├── main.py
├── get_trace_from_vid_file.py
├── get_pulse_signal_from_traces.py
├── get_hr_from_pulse.py
├── utils.py
├── requirements.txt
├── rppg_chrom_ready_submission.ipynb
├── .gitignore
├── README.md
│
└── after-exercise/
    ├── gtdump.xmp
    └── results_figures/
        ├── 01_raw_rgb_traces.png
        ├── 02_chrom_processing_steps.png
        ├── 03_hr_comparison.png
        ├── 03_hr_comparison_lab_style.png
        ├── 04_error_histogram.png
        ├── 05_bland_altman.png
        ├── 06_rppg_spectrogram.png
        ├── 07_rppg_fft_spectrum.png
        ├── 08_ppg_fft_spectrum.png
        ├── 09_better_rppg_spectrogram.png
        ├── 10_error_over_time.png
        ├── 11_simple_snr_comparison.png
        └── hr_results.csv
```

---

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

If needed, install the main packages manually:

```bash
pip install numpy scipy matplotlib opencv-python
```

---

## How to Run

Run the project with:

```bash
python main.py --VIDFOLDER after-exercise --OUTFOLDER after-exercise --WINLENGTHSEC 15 --VERBOSE 1
```

Arguments:

```text
--VIDFOLDER       Folder containing the video and ground-truth file
--OUTFOLDER       Folder where output files are saved
--WINLENGTHSEC    Sliding window length in seconds
--VERBOSE         Shows plots during execution
```

---

## Notebook Version

A notebook version is included:

```text
rppg_chrom_ready_submission.ipynb
```

The notebook contains the same processing pipeline and is prepared for submission.

---

## Notes About the Dataset

The raw video file is not included in this repository because video files can be large.

The `.gitignore` file ignores large video files and generated MATLAB cache files such as:

```text
after-exercise/vid.avi
after-exercise/rgbTraces.mat
after-exercise/pulseTrace.mat
```

The result figures are included because they show the final output of the implementation.

---

## Conclusion

I successfully implemented a remote PPG heart-rate estimation pipeline.

I extracted RGB traces from the video, normalized the signals, applied the CHROM method, and estimated heart rate using FFT in a sliding window.

The final remote PPG heart-rate curve follows the contact PPG curve well, and the result shows the expected decrease in heart rate after exercise.

The project also saves all important plots automatically for analysis and submission.