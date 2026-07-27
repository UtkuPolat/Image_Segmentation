import torch

from torch.utils.data import DataLoader
from torch import nn

from dataset.pascal_voc import PascalVOCSegmentation
from models.unet import UNet

from training.trainer import Trainer

from utils.logger import Logger
from utils.checkpoint import save_checkpoint

dataset = PascalVOCSegmentation(
    root="data/VOCdevkit/VOC2012",
    image_set="train"
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = UNet(
    in_channels=3,
    num_classes=21
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(ignore_index=255)
trainer = Trainer(
    model,
    optimizer,
    criterion,
    device,
)
logger = Logger()

epochs = 5
best_loss = float("inf")

for epoch in range(epochs):

    loss, epoch_time = trainer.train_epoch(loader)

    logger.update(loss)

    logger.print_epoch(
        epoch + 1,
        loss,
        epoch_time,
    )

    if loss < best_loss:

        best_loss = loss

        save_checkpoint(
            model,
            "weights/unet_best.pth"
        )