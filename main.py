import torch

from models.unet import UNet


if __name__ == "__main__":

    model = UNet(in_channels=3, num_classes=21)

    x = torch.randn(1, 3, 256, 256)

    y = model(x)

    print(model)

    print(y.shape)