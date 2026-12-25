import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.signal import get_window

st.set_page_config(page_title="Windowing & Spectral Leakage", layout="wide")


def get_win(name, n, beta=8.0):
    if name == "Rectangular":
        return get_window("boxcar", n, fftbins=True)
    if name == "Hann":
        return get_window("hann", n, fftbins=True)
    if name == "Hamming":
        return get_window("hamming", n, fftbins=True)
    if name == "Blackman":
        return get_window("blackman", n, fftbins=True)
    if name == "Kaiser":
        return get_window(("kaiser", beta), n, fftbins=True)
    raise ValueError(f"Unknown window: {name}")


def load_custom_signal(uploaded_file, pasted_text):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        numeric_cols = df.select_dtypes(include=[np.number])
        if numeric_cols.empty:
            return None
        return numeric_cols.iloc[:, 0].to_numpy(dtype=float)

    if pasted_text.strip():
        tokens = pasted_text.replace(",", " ").split()
        return np.array(tokens, dtype=float)

    return None


def calc_window_stats(w, fs):
    n = len(w)
    nfft = max(2**15, 64 * n)
    W = np.abs(np.fft.rfft(w, nfft))
    W = W / W[0]
    bins = np.arange(len(W)) * n / nfft

    # First local minimum after the main lobe
    null_idx = None
    for i in range(1, len(W) - 1):
        if W[i] < W[i - 1] and W[i] <= W[i + 1]:
            null_idx = i
            break

    if null_idx is not None:
        mlw_bins = 2.0 * bins[null_idx]
        psl_db = 20.0 * np.log10(max(np.max(W[null_idx:]), 1e-12))
    else:
        mlw_bins = np.nan
        psl_db = np.nan

    # -3 dB bandwidth
    thresh = 10 ** (-3.0 / 20.0)
    below = np.where(W < thresh)[0]
    bw3 = 2.0 * bins[below[0]] if len(below) > 0 else np.nan

    cg = np.sum(w) / n
    enbw = n * np.sum(w**2) / (np.sum(w) ** 2)
    scallop = 20.0 * np.log10(np.interp(0.5, bins, W))

    return {
        "MLW (bins)": round(mlw_bins, 3),
        "MLW (Hz)": round(mlw_bins * (fs / n), 3),
        "-3 dB BW (bins)": round(bw3, 3),
        "PSL (dB)": round(psl_db, 3),
        "Coherent Gain": round(cg, 3),
        "ENBW (bins)": round(enbw, 3),
        "Scalloping Loss (dB)": round(scallop, 3),
    }


def draw_spectrum_plot(freqs, spectra_db, names, xlim, ylim, title):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for nm in names:
        ax.plot(freqs, spectra_db[nm], label=nm, lw=1.3)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    st.pyplot(fig)
    plt.close(fig)


st.title("Windowing Effects & Spectral Leakage Analyzer")

with st.sidebar:
    st.subheader("Signal")
    sig_type = st.radio("Type", ["Single tone", "Two tones", "Custom input"])
    fs = st.number_input("Sampling rate fs (Hz)", 10.0, 1e6, 1000.0, step=100.0)

    x = None
    if sig_type == "Custom input":
        uploaded = st.file_uploader("Upload CSV or TXT", type=["csv", "txt"])
        pasted = st.text_area("Or paste numbers (comma, space, or newline separated)")
        try:
            x = load_custom_signal(uploaded, pasted)
        except ValueError:
            st.error("Could not parse pasted text as numbers.")
        except Exception as err:
            st.error(f"Error reading file: {err}")

        if x is None or len(x) < 8:
            st.info("Need at least 8 samples. Using a default 100 Hz tone for now.")
            x = None
        else:
            N = st.slider("Use first N samples", 8, len(x), min(len(x), 256))
            x = x[:N]
            n = np.arange(N)
            bin_hz = fs / N

    if x is None:
        N = st.slider("Length N (samples)", 16, 2048, 128, step=16)
        bin_hz = fs / N
        f1 = st.number_input("f1 (Hz)", 0.1, fs / 2 - 0.1, 100.0, step=0.5)
        if st.checkbox("Snap f1 to DFT bin"):
            f1 = round(f1 / bin_hz) * bin_hz
            st.caption(f"f1 = {f1:.3f} Hz ({f1 / bin_hz:.1f} bins)")
        a1 = st.number_input("A1", 0.01, 100.0, 1.0)

        n = np.arange(N)
        x = a1 * np.sin(2 * np.pi * f1 * n / fs)

        if sig_type == "Two tones":
            f2 = st.number_input("f2 (Hz)", 0.1, fs / 2 - 0.1, 130.0, step=0.5)
            a2 = st.number_input("A2", 0.0001, 100.0, 0.05, format="%.4f")
            x = x + a2 * np.sin(2 * np.pi * f2 * n / fs)

        snr = st.slider("SNR (dB), 100 = clean", 10, 100, 100)
        if snr < 100:
            p_sig = np.mean(x**2)
            x = x + np.random.normal(0, np.sqrt(p_sig / (10 ** (snr / 10))), N)

    st.subheader("Windows")
    window_options = ["Rectangular", "Hann", "Hamming", "Blackman", "Kaiser"]
    selected = st.multiselect(
        "Compare windows",
        window_options,
        default=["Rectangular", "Hann", "Hamming", "Blackman"],
    )
    beta = st.slider("Kaiser beta", 0.0, 20.0, 8.0, 0.5) if "Kaiser" in selected else 8.0

    st.subheader("Display")
    pad = st.selectbox("Zero-padding", [1, 2, 4, 8, 16], index=3)
    normalize = st.checkbox("Normalize peak to 0 dB", value=True)
    db_floor = st.slider("dB floor", -180, -40, -120, step=5)
    f_range = st.slider("Frequency range (Hz)", 0.0, fs / 2, (0.0, fs / 2))

if not selected:
    st.warning("Select at least one window.")
    st.stop()

nfft = N * pad
freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

windows = {}
mags = {}
spectra_db = {}
stats_rows = []

for nm in selected:
    w = get_win(nm, N, beta=beta)
    windows[nm] = w

    # Scale by sum(w) for coherent gain and 2 for one-sided rfft
    mag = (np.abs(np.fft.rfft(x * w, nfft)) / np.sum(w)) * 2.0
    db = 20.0 * np.log10(np.maximum(mag, 1e-12))
    if normalize:
        db = db - np.max(db)

    mags[nm] = mag
    spectra_db[nm] = db

    row = calc_window_stats(w, fs)
    row["Window"] = nm
    stats_rows.append(row)

metrics_df = pd.DataFrame(stats_rows).set_index("Window")

tab_spec, tab_time, tab_metrics = st.tabs(["Spectra", "Time Domain", "Metrics"])

with tab_spec:
    draw_spectrum_plot(
        freqs,
        spectra_db,
        selected,
        f_range,
        (db_floor, 5),
        "Windowed Magnitude Spectra",
    )

    st.subheader("Main-Lobe Zoom")
    peak_hz = freqs[int(np.argmax(mags[selected[0]]))]
    span = st.slider("Zoom span (bins)", 2.0, 30.0, 10.0, 0.5)
    half_w = (span * bin_hz) / 2.0
    draw_spectrum_plot(
        freqs,
        spectra_db,
        selected,
        (max(0.0, peak_hz - half_w), min(fs / 2, peak_hz + half_w)),
        (max(db_floor, -80), 5),
        "Zoom Around Peak",
    )

with tab_time:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax1.plot(n, x, color="black", lw=1, label="x[n]")
    amp = max(np.max(np.abs(x)), 1e-12)
    for nm in selected:
        ax1.plot(n, windows[nm] * amp, "--", lw=1, alpha=0.7, label=nm)
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Signal & Window Envelopes")
    ax1.legend(ncol=3, fontsize=8)
    ax1.grid(alpha=0.3)

    pick = st.selectbox("Inspect windowed signal", selected)
    ax2.plot(n, x * windows[pick])
    ax2.set_title(f"x[n] * w[n] ({pick})")
    ax2.set_xlabel("Sample n")
    ax2.set_ylabel("Amplitude")
    ax2.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

with tab_metrics:
    st.dataframe(metrics_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for nm in selected:
        x_val = metrics_df.loc[nm, "MLW (bins)"]
        y_val = metrics_df.loc[nm, "PSL (dB)"]
        ax.scatter(x_val, y_val, s=80)
        ax.annotate(nm, (x_val, y_val), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Main-lobe width (bins)")
    ax.set_ylabel("Peak side-lobe level (dB)")
    ax.set_title("Main-Lobe Width vs. Peak Side-Lobe Level")
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)