import torch
from torch import nn
from config import device, MODEL_PATH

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