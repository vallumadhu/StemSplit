import torch
from huggingface_hub import hf_hub_download


SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
CHUNK_DURATION = 2
CHUNK_SIZE = SR * CHUNK_DURATION
HOP_SAMPLES = CHUNK_SIZE // 2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = hf_hub_download(repo_id="vallumadhu/unet_denoiser", filename="unet_denoiser.pt")

