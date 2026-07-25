import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import correlate

sample_rate = 16000          # Hz
window_duration_seconds = 0.03   # 30 ms — covers ~2.4 cycles at 80 Hz
window_samples = int(window_duration_seconds * sample_rate)  # 480 samples

min_pitch_hz = 80
max_pitch_hz = 300
min_lag = int(sample_rate / max_pitch_hz)   # shortest period to search
max_lag = int(sample_rate / min_pitch_hz)   # longest period to search


def load_audio(file_path):
    try:
        y, sr = librosa.load(file_path, sr=sample_rate)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None, None
    print(len(y) /sr)
    if len(y) < window_samples:
            print("Audio file is too short for analysis.")
            return None, None
    return y, sr

y, sr = load_audio("C:/Users/jf290/Desktop/Hackathon/vocal_stress/audio samples/voice_sample1.mp3")

def autocorrelation_pitch_detection(win):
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

first_window = y[:window_samples]

def track_pitch_over_time(audio, sr):
    pitch_values = []
    num_windows = len(audio) // window_samples

    for i in range(num_windows):
        start = i * window_samples
        end = start + window_samples
        window = audio[start:end]
        pitch = autocorrelation_pitch_detection(window)
        pitch_values.append(pitch)

    return pitch_values

pitches = track_pitch_over_time(y, sr)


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

filtered_pitches = filter_pitch_values(pitches, min_pitch_hz, max_pitch_hz)
jitter = compute_jitter(filtered_pitches)
print(f"Jitter: {jitter:.2f}%")


import matplotlib.pyplot as plt
plt.plot(pitches)
plt.xlabel("Window number")
plt.ylabel("Pitch (Hz)")
plt.show()

plt.specgram(np.array(y), Fs=sr, NFFT=1024, noverlap=512)
tt = np.arange(len(pitches)) * (window_samples / sample_rate)
plt.plot(tt, pitches, 'r--')
plt.ylim(0, 400)
plt.xlim(0, tt[-1])
plt.grid()
plt.xlabel('window times (s)')
plt.ylabel('Pitch (Hz)')
plt.colorbar()
plt.show()

