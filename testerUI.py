import os
import subprocess
import sys
from PyQt6.QtWidgets import QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QWidget, QLineEdit
import Classification
import NVD
import time
import threading


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Display Image with PyQt")
        self.setGeometry(100, 100, 300, 300)

        self.create_button = QPushButton("Create", clicked=self.createButtonClicked)
        self.pause_button = QPushButton("Pause", clicked=self.pauseButtonClicked)
        self.stop_button = QPushButton("Stop", clicked=self.stopButtonClicked)
        self.inference_button = QPushButton("Inference", clicked=self.inferenceButtonClicked)
        self.load_button = QPushButton("Load")
        self.save_button = QPushButton("Save", clicked=self.saveButtonClicked)
        self.epoch = QLabel("Epoch:")
        self.train_loss = QLabel("Train Loss:")
        self.train_acc = QLabel("Train Accuracy:")
        self.valid_loss = QLabel("Valid Loss:")
        self.valid_acc = QLabel("Valid Accuracy:")
        self.sm = QLabel("GPU SM:")
        self.mem = QLabel("GPU Mem:")
        self.filename = QLabel("Filename:")
        self.label = QLabel("Label:")
        self.pred_class = QLabel("Prediction:")
        self.pred_score = QLabel("Score:")
        self.epoch_edit = QLineEdit()
        self.message = QLabel("Message:")
        self.message.setStyleSheet("color: red")

        layout = QVBoxLayout()
        layout.addWidget(self.message)
        layout.addWidget(self.epoch_edit)
        layout.addWidget(self.create_button)
        layout.addWidget(self.pause_button)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.inference_button)
        layout.addWidget(self.load_button)
        layout.addWidget(self.save_button)
        layout.addWidget(self.epoch)
        layout.addWidget(self.train_loss)
        layout.addWidget(self.train_acc)
        layout.addWidget(self.valid_loss)
        layout.addWidget(self.valid_acc)
        layout.addWidget(self.sm)
        layout.addWidget(self.mem)
        layout.addWidget(self.filename)
        layout.addWidget(self.label)
        layout.addWidget(self.pred_class)
        layout.addWidget(self.pred_score)

        widget = QWidget(self)
        self.setCentralWidget(widget)
        widget.setLayout(layout)

        self.show()

        self.myDL = Classification.MyDeepLearning(callback=self.callback)
        nvd = NVD.NVD(callback=self.metric_cb)

        # self.dataset = r"E:\Flexible feeder\PythonProject\Dataset2"
        self.dataset = r"C:\Users\behxi\PycharmProjects\Software\pythonProject2\Dataset2"

    def metric_cb(self, arg):
        features = arg.features
        for key, value in features.items():
            match key:
                case 'sm':
                    self.sm.setText(f"GPU SM: {value}%")
                case 'mem':
                    self.mem.setText(f"GPU Mem: {value}%")

    def createButtonClicked(self):
        try:
            epoch = int(self.epoch_edit.text())
            # Classification.Model.mobileNetV3(),
            if not self.myDL.createModel(self.dataset, Classification.Model.mobileNetV3(), epoch, 0.001):
                self.message.setText("Message: Instance is busy.")
        except ValueError:
            self.message.setText("Message: Invalid epoch number.")

        # value = self.myDL.process(n=23, blocking=False)
        # if isinstance(value, int):
        #     self.epoch.setText(f"Epoch: {value:02d}")

    def pauseButtonClicked(self):
        try:
            epoch = int(self.epoch_edit.text())
            if not self.myDL.pauseResume(epoch):
                self.message.setText("Message: Training is not started.")
        except ValueError:
            if not self.myDL.pauseResume():
                self.message.setText("Message: Training is not started.")

    def stopButtonClicked(self):
        if not self.myDL.endTraining():
            self.message.setText("Message: Training is not started.")

    def inferenceButtonClicked(self):
        self.myDL.inferenceFromFile(self.dataset)

    def saveButtonClicked(self):
        self.myDL.saveModel("myModelCheckpoint")

    # myModelCheckpoint.pth

    # Upgrade to dict.dispatch for higher performance
    def callback(self, arg: Classification.Payload):
        match arg.event:
            case Classification.Event.training_results:
                self.graph_cb(arg.features)
            case Classification.Event.inference_result:
                self.infer_cb(arg.features)
            case Classification.Event.training_paused:
                self.pause_button.setText("Resume")
            case Classification.Event.training_resumed:
                self.pause_button.setText("Pause")
            case Classification.Event.process_done:
                for key, item in arg.features.items():
                    if key == Classification.Feature.exception:
                        self.message.setText(f"Message: {item}")
                    elif key == Classification.Feature.path:
                        print(f"Path: {item}")

    def graph_cb(self, arg: dict):
        for key, item in arg.items():
            match key:
                case Classification.Feature.running_epoch:
                    self.epoch.setText(f"Epoch: {item:02d}")
                case Classification.Feature.train_loss:
                    self.train_loss.setText(f"Train Loss: {item:.4f}")
                case Classification.Feature.train_accuracy:
                    self.train_acc.setText(f"Train Accuracy: {item:.2%}")
                case Classification.Feature.valid_loss:
                    self.valid_loss.setText(f"Valid Loss: {item:.4f}")
                case Classification.Feature.valid_accuracy:
                    self.valid_acc.setText(f"Valid Accuracy: {item:.2%}")

    def infer_cb(self, arg: dict):
        for key, item in arg.items():
            match key:
                case Classification.Feature.filename:
                    txt = self.filename.text()
                    self.filename.setText(f"{txt}, {os.path.basename(item)}")
                case Classification.Feature.label:
                    txt = self.label.text()
                    print(f"{txt}, {item}")
                    self.label.setText(f"{txt}, {item}")
                case Classification.Feature.pred_class:
                    txt = self.pred_class.text()
                    print(f"{txt}, {item}")
                    self.pred_class.setText(f"{txt}, {item}")
                case Classification.Feature.pred_score:
                    txt = self.pred_score.text()
                    print(f"{txt}, {item:.2f}")
                    self.pred_score.setText(f"{txt}, {item:.2f}")


if __name__ == '__main__':
    app = QApplication(sys.argv)

    # create the main window and display it
    window = MainWindow()

    # start the event loop
    sys.exit(app.exec())
