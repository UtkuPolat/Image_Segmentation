import time



class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device,
    ):

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def train_epoch(self, dataloader):

        self.model.train()
        running_loss = 0.0
        start = time.time()

        for images, masks in dataloader:

            images = images.to(self.device)
            masks = masks.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)

            loss = self.criterion(outputs, masks)
            loss.backward()

            self.optimizer.step()

            running_loss += loss.item()

        epoch_time = time.time() - start

        return running_loss / len(dataloader), epoch_time