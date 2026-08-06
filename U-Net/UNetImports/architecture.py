import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    As the convolutions always come in pairs, define this double convolution
    for brevity. Inserts a 2D dropout between the two conv-ReLU blocks by
    default, matching the publication-pipeline training configuration.
    """

    def __init__(self, in_channels, out_channels, use_dropout=True, dropout_p=0.1):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ]

        # Add dropout after the first conv+relu when enabled.
        if use_dropout:
            layers.append(nn.Dropout2d(p=dropout_p))

        layers.extend([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        ])

        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    """A small U-Net implementation.

    Parameters:
    - in_channels: number of input channels
    - out_channels: number of output channels (classes)
    - use_dropout: whether to insert dropout in DoubleConv blocks
    - dropout_p: dropout probability used when use_dropout=True
    """

    def __init__(self, in_channels=1, out_channels=2, use_dropout=True, dropout_p=0.1):
        super().__init__()

        # Pooling to be used after every downsampling module
        self.pool = nn.MaxPool2d(2)

        # Contracting path
        self.enc1 = DoubleConv(in_channels, 64, use_dropout=use_dropout, dropout_p=dropout_p)
        self.enc2 = DoubleConv(64, 128, use_dropout=use_dropout, dropout_p=dropout_p)
        self.enc3 = DoubleConv(128, 256, use_dropout=use_dropout, dropout_p=dropout_p)
        self.enc4 = DoubleConv(256, 512, use_dropout=use_dropout, dropout_p=dropout_p)

        self.bottleneck = DoubleConv(512, 1024, use_dropout=use_dropout, dropout_p=dropout_p)

        # Expanding path
        # Each DoubleConv has double input channels as output channels due to skip connections
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512, use_dropout=use_dropout, dropout_p=dropout_p)

        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256, use_dropout=use_dropout, dropout_p=dropout_p)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128, use_dropout=use_dropout, dropout_p=dropout_p)

        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64, use_dropout=use_dropout, dropout_p=dropout_p)

        # Final output
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)


    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.upconv4(b)
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.upconv3(d4)
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)
