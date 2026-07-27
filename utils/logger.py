class Logger:

    def __init__(self):

        self.train_loss = []

    def update(self, loss):

        self.train_loss.append(loss)

    def print_epoch(self, epoch, loss, time):

        print(
            f"Epoch {epoch:3d} | "
            f"Loss: {loss:.4f} | "
            f"Time: {time:.2f}s"
        )