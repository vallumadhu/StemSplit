import torch


SR = 24000
N_FFT = 1024
HOP_LENGTH = 256
CHUNK_DURATION = 2
CHUNK_SIZE = SR * CHUNK_DURATION
HOP_SAMPLES = CHUNK_SIZE // 2


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./unet_denoiser.pt"