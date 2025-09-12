"""
class TrainingPlotCallback(tf.keras.callbacks.Callback):
    def __init__(self, plotter, save_path="loss_plot.png"):
        super().__init__()
        self.plotter = plotter
        self.save_path = save_path
        self.epochs = []
        self.train_losses = []
        self.val_losses = []

    def on_epoch_end(self, epoch, logs=None):
        if logs:
            loss = logs.get("loss", 0.0)
            val_loss = logs.get("val_loss", 0.0)

            self.epochs.append(epoch)
            self.train_losses.append(loss)
            self.val_losses.append(val_loss)

            self.plotter.update_plot.emit(epoch, loss, val_loss)

    def on_train_end(self, logs=None):
        # Optional: Save the data to disk as image/text
        print("✅ Training complete, loss history:")
        for e, l, v in zip(self.epochs, self.train_losses, self.val_losses):
            print(f"Epoch {e + 1}: Loss = {l:.4f}, Val Loss = {v:.4f}")
"""

