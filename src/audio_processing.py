import numpy as np
import librosa
import noisereduce as nr
from scipy.signal import butter, sosfiltfilt
from src.config import SR_PANNS


def bandpass_filter(y, sr, low=50.0, high=14000.0, order=4):
    # PANNs (Seção VI-A)
    # "The lower and upper cut-off frequencies of the mel banks
    # are set to 50 Hz and 14 kHz to remove low frequency noise
    # and the aliasing effects."
    nyq = 0.5 * sr
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, y)


def normalize_rms(y, target_rms=0.1, max_peak=0.99):
    rms = np.sqrt(np.mean(y ** 2))
    if rms > 1e-8:
        y = y * (target_rms / rms)

    peak = np.max(np.abs(y))
    if peak > max_peak:
        y = y * (max_peak / peak)
    return y


def preprocess_audio(wav_path, start_time, end_time, sr=SR_PANNS):
    # Carrega em 32 kHz mono, limpa ruído, corta em [start_time:end_time] e normaliza.
    y, sr = librosa.load(wav_path, sr=sr, mono=True, res_type="soxr_hq")
    # "we convert all audio clips to monophonic and resample them to 32 kHz."
    
    if len(y) < int(0.25 * sr):
        return None

    y = y - np.mean(y)                          # Remove DC offset
    y = bandpass_filter(y, sr, 50.0, 14000.0)   # Faixa útil do PANNs
    y = nr.reduce_noise(y=y, sr=sr)             # Redução espectral de ruído

    # Corte entre a primeira e a última locução (sem pausas nas pontas)
    start_sample = max(0, int(start_time * sr))
    end_sample = min(len(y), int(end_time * sr))
    y = y[start_sample:end_sample]

    if len(y) < int(0.2 * sr):
        return None

    y = normalize_rms(y)
    return np.nan_to_num(y, nan=0.0).astype(np.float32)


def extract_pause_vector(tg, start_time, end_time, num_parts=100):
    # Retorna (0 = locução, 1 = pausa).
    duration = end_time - start_time
    pauses = np.zeros(num_parts, dtype=np.float32)
    if duration <= 0:
        return pauses

    for interval in tg.getFirst(tg[0].name):
        if interval.mark.strip().lower() != "pausa":
            continue
        if interval.maxTime <= start_time or interval.minTime >= end_time:
            continue

        rel_start = max(0.0, interval.minTime - start_time)
        rel_end = min(duration, interval.maxTime - start_time)

        i0 = max(0, min(num_parts - 1, int((rel_start / duration) * num_parts)))
        i1 = max(0, min(num_parts, int((rel_end / duration) * num_parts)))
        if i1 > i0:
            pauses[i0:i1] = 1.0

    return pauses