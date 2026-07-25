from fastapi import FastAPI, UploadFile
import numpy as np
import librosa
import io
import anthropic
from scipy.signal import correlate

app = FastAPI()
client = anthropic.Anthropic(api_key="Insert your API key here")

@app.get("/")
def root():
    return {"status": "Vocal stress API running"}

sample_rate = 16000          # Hz
window_duration_seconds = 0.03   # 30 ms — covers ~2.4 cycles at 80 Hz
window_samples = int(window_duration_seconds * sample_rate)  # 480 samples

min_pitch_hz = 80
max_pitch_hz = 300
min_lag = int(sample_rate / max_pitch_hz)   # shortest period to search
max_lag = int(sample_rate / min_pitch_hz)   # longest period to search

def autocorrelation_pitch_detection(win, sr):
    # Use the first window_samples of the audio for pitch detection
    windowed_signal = win
    
    # Compute the autocorrelation of the windowed signal
    autocorr = correlate(windowed_signal, windowed_signal, mode='full')
    autocorr = autocorr[len(autocorr)//2:]  # Keep only the second half

    # Find the lag corresponding to the maximum autocorrelation within the pitch range
    lag_range = autocorr[min_lag:max_lag]
    peak_lag = np.argmax(lag_range) + min_lag  # Adjust index to account for min_lag

    # Calculate the pitch frequency
    pitch_frequency = sr / peak_lag if peak_lag != 0 else 0
    return pitch_frequency


def track_pitch_over_time(audio, sr):
    pitch_values = []
    num_windows = len(audio) // window_samples

    for i in range(num_windows):
        start = i * window_samples
        end = start + window_samples
        window = audio[start:end]
        pitch = autocorrelation_pitch_detection(window, sr)
        pitch_values.append(pitch)

    return pitch_values


def filter_pitch_values(pitch_values, min_pitch_hz, max_pitch_hz, buffer=10):
    filtered_pitches = [
        p for p in pitch_values 
        if p > (min_pitch_hz + buffer) and p < (max_pitch_hz - buffer)
    ]
    return filtered_pitches

def compute_jitter(pitch_track):
    # Compute jitter as the average absolute difference between consecutive pitch values
    pitch_diffs = np.diff(pitch_track)
    jitter_percent = (np.mean(np.abs(pitch_diffs)) / np.mean(pitch_track)) * 100
    return jitter_percent

def generate_summary(jitter_percent):
    if jitter_percent < 15:
        return "Your voice showed strong pitch stability, suggesting a calm, steady vocal pattern."
    elif jitter_percent < 30:
        return "Your voice showed moderate pitch variation, which can be associated with normal speech or mild stress."
    else:
        return "Your voice showed notable pitch instability, which can be associated with stress or fatigue."

@app.post("/analyze")
async def analyze(file: UploadFile):
    try:
        audio_bytes = await file.read()
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=sample_rate)

        if len(y) < window_samples:
            return {"error": "Audio file too short for analysis"}

        pitches = track_pitch_over_time(y, sr)
        filtered = filter_pitch_values(pitches, min_pitch_hz, max_pitch_hz)

        if len(filtered) < 2:
            return {"error": "Not enough voiced audio detected"}

        jitter = compute_jitter(filtered)
        try:
            summary = generate_summary(round(jitter, 2))
        except Exception as e:
            summary = f"Summary unavailable: {e}"


        return {
            "jitter_percent": round(jitter, 2),
            "num_windows_analyzed": len(filtered),
            "duration_seconds": round(len(y) / sr, 2),
            "summary": summary,
            "disclaimer": "This is a wellness/informational tool, not a medical diagnosis."
        }


    except Exception as e:
        return {"error": f"Something went wrong processing the audio: {e}"}