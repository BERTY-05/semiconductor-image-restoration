import torch
import torch.nn as nn


class BaselineRestorationCNN(nn.Module):
    """
    Lightweight baseline for semiconductor image restoration.

    Input:
        [B, 1, 128, 128]

    Output:
        [B, 1, 256, 256]
    """

    def __init__(self):
        super().__init__()

        # Upsample from 128x128 to 256x256
        self.upsample = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        # CNN restoration layers
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x = self.upsample(x)
        x = self.network(x)
        return x


if __name__ == "__main__":

    model = BaselineRestorationCNN()

    # Test with one fake input
    test_input = torch.randn(1, 1, 128, 128)

    with torch.no_grad():
        output = model(test_input)

    print("=" * 60)
    print("BASELINE MODEL TEST")
    print("=" * 60)

    print(f"Input shape : {test_input.shape}")
    print(f"Output shape: {output.shape}")

    parameters = sum(p.numel() for p in model.parameters())

    print(f"Parameters  : {parameters:,}")

    print("=" * 60)

    if output.shape == (1, 1, 256, 256):
        print("MODEL TEST PASSED!")
    else:
        print("MODEL TEST FAILED!")