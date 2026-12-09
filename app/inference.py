import torch
from torch.nn import functional as F
import librosa
import numpy as np
from unet import model
from config import SR,N_FFT,HOP_LENGTH,CHUNK_DURATION,CHUNK_SIZE,HOP_SAMPLES,device


@torch.no_grad()
def denoise_audio(audio):

    y = audio.astype(np.float32)
    orig_len = len(y)

    if orig_len == 0:
        raise ValueError("Empty audio file")

    # Pad audio shorter than one chunk
    if orig_len < CHUNK_SIZE:
        y = np.pad(y, (0, CHUNK_SIZE - orig_len), mode="reflect" if orig_len > 1 else "edge")

    starts = list(range(0, len(y) - CHUNK_SIZE + 1, HOP_SAMPLES))
    last_start = len(y) - CHUNK_SIZE

    if starts[-1] != last_start:
        starts.append(last_start)


    denoised_out = np.zeros_like(y, dtype=np.float32)
    weight_sum = np.zeros_like(y, dtype=np.float32)

    base_window = np.hanning(CHUNK_SIZE).astype(np.float32)

    for idx, start in enumerate(starts):

        end = start + CHUNK_SIZE
        chunk = y[start:end]

        window = base_window.copy()

        if idx == 0:
            window[:CHUNK_SIZE // 2] = 1.0

        if idx == len(starts) - 1:
            window[CHUNK_SIZE // 2:] = 1.0

        stft = librosa.stft(chunk, n_fft=N_FFT, hop_length=HOP_LENGTH, window="hann")

        ri = np.stack(
            [stft.real, stft.imag],
            axis=0
        ).astype(np.float32)

        inp = torch.from_numpy(
            ri[:, :512, :188]
        ).unsqueeze(0).to(device)

        inp = F.pad(inp, (0, 4, 0, 0))
        pred = model(inp)

        pred = pred[:, :, :512, :188]
        pred = F.pad(pred, (0, 0, 0, 1))

        pred = pred.squeeze(0).cpu().numpy()

        pred_complex = pred[0] + 1j * pred[1]

        clean_wav = librosa.istft(pred_complex, hop_length=HOP_LENGTH, window="hann", length=CHUNK_SIZE)

        # Weighted overlap-add
        denoised_out[start:end] += clean_wav * window
        weight_sum[start:end] += window

    # Normalize and restore original length
    denoised_out /= np.maximum(weight_sum, 1e-8)
    denoised_out = denoised_out[:orig_len]

    return denoised_out