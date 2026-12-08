# I built this pipeline specifically for Hugging Face Spaces, not for local execution.

import torch
import librosa
import numpy as np
import gradio as gr
from torch import nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


# Constants
SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
CHUNK_DURATION = 2
CHUNK_SIZE = SR * CHUNK_DURATION
HOP_SAMPLES = CHUNK_SIZE // 2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = hf_hub_download(
    repo_id="vallumadhu/unet_denoiser",
    filename="unet_denoiser.pt"
)

# Unet Architecture
class UNET(nn.Module):
    def __init__(self,in_channels=2, out_channels=2, features=(32, 64, 128, 256)):
        super().__init__()

        self.encoders = nn.ModuleList()
        current = in_channels
        for feature in features:
            self.encoders.append(self.conv_block(current, feature))
            current = feature

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = nn.Sequential(
            self.conv_block(features[-1], features[-1] * 2),
            nn.Dropout2d(0.2),
        )

        self.up_convs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        for feature in reversed(features):
            self.up_convs.append(self.up_conv(feature * 2, feature))
            self.dec_blocks.append(self.conv_block(feature * 2, feature))

        self.final = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.LeakyReLU(inplace=True),
        )

    def up_conv(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        noisy_input = x
        skips = []

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, dec, skip in zip(self.up_convs, self.dec_blocks, reversed(skips)):
            x = up(x)
            x = torch.cat((skip, x), dim=1)
            x = dec(x)

        mask = self.final(x)

        xr, xi = noisy_input[:, 0:1], noisy_input[:, 1:2]
        mr, mi = mask[:, 0:1], mask[:, 1:2]

        real = xr * mr - xi * mi
        imag = xr * mi + xi * mr

        return torch.cat([real, imag], dim=1)

model = UNET(in_channels=2, out_channels=2, features=(32, 64, 128, 256)).to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device, weights_only=True)
)

model.eval()


@torch.no_grad()
def denoise_audio(audio_path):

    y, _ = librosa.load(audio_path, sr=SR, mono=True)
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


# Gradio Interface

def enhance(audio_path):
    if audio_path is None:
        raise gr.Error("Please upload an audio file.")

    return SR, denoise_audio(audio_path)


demo = gr.Interface(
    fn=enhance,
    inputs=gr.Audio(type="filepath", label="Noisy Audio"),
    outputs=gr.Audio(label="Enhanced Audio"),
    title="Unet Denoiser",
    description="Remove unwanted background noise from your audio.",
    submit_btn="Denoise Audio",
    clear_btn="Clear"
)

if __name__ == "__main__":
    demo.queue().launch()