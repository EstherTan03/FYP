import os

from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton,
    QMessageBox, QScrollArea, QGridLayout, QFrame
)

import Classification
from trainingUI import myDL


def get_available_trainings():
    if not os.path.exists("training"):
        os.makedirs("training")
        return []

    training_names = [
        tname for tname in os.listdir("training")
        if os.path.isdir(os.path.join("training", tname))
    ]
    training_names.sort(
        key=lambda x: os.path.getmtime(os.path.join("training", x)),
        reverse=True
    )
    return training_names


# def get_available_trainings():
#     if not os.path.exists("training"):
#         os.makedirs("training")
#         return []
#
#     valid_trainings = []
#     for tname in os.listdir("training"):
#         training_path = os.path.join("training", tname)
#         if os.path.isdir(training_path):
#             required_files = ['model.h5', 'label_map.json']
#             if all(os.path.exists(os.path.join(training_path, f)) for f in required_files):
#                 valid_trainings.append(tname)
#
#     valid_trainings.sort(key=lambda x: os.path.getmtime(os.path.join("training", x)), reverse=True)
#     return valid_trainings


class EvaluationSignals(QObject):
    update_display = pyqtSignal(str)


class InferencePage(QWidget):
    def __init__(self):
        super().__init__()

        # self.dataset = r"C:\Users\behxi\PycharmProjects\Software\pythonProject2\Dataset"

        self.predictions_cache = []
        self.current_file_paths = []
        self.signals = EvaluationSignals()

        self.class_combo = QComboBox()
        self.training_combo = QComboBox()
        self.grid_layout = QGridLayout()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        training_row = QHBoxLayout()
        training_label = QLabel("Select Training:")
        training_label.setStyleSheet("font-size: 14px; color: white;")
        training_row.addWidget(training_label)

        self.training_combo.addItems(get_available_trainings())
        # self.training_combo.addItems([r"Dataset", r"Dataset2"])
        self.training_combo.setStyleSheet("background-color: #2e2e2e; color: white; padding: 4px;")
        self.training_combo.setMinimumWidth(150)
        # self.training_combo.currentIndexChanged.connect(self.handle_training_changed)
        training_row.addWidget(self.training_combo)
        training_row.addStretch()

        layout.addLayout(training_row)

        controls = QHBoxLayout()
        class_label = QLabel("Filter by class:")
        class_label.setStyleSheet("color: white;")
        controls.addWidget(class_label)

        self.update_class_selector()
        self.class_combo.setStyleSheet("QComboBox { min-width: 120px; }")
        self.class_combo.currentTextChanged.connect(self.on_class_selected)
        controls.addWidget(self.class_combo)
        controls.addStretch()

        inf_button = QPushButton("Inference Images")
        inf_button.setStyleSheet("""
            QPushButton {
                background-color: #0078D7;
                color: white;
                padding: 8px 16px;
                border-radius: 4px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #106EBE;
            }
        """)
        inf_button.clicked.connect(self.inference_button)
        controls.addWidget(inf_button)
        layout.addLayout(controls)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("background: transparent; border: none;")

        image_container = QWidget()
        self.grid_layout.setSpacing(15)
        self.grid_layout.setContentsMargins(5, 5, 5, 5)
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        image_container.setLayout(self.grid_layout)

        scroll_area.setWidget(image_container)
        layout.addWidget(scroll_area)

    def inference_button(self):
        dataset = "training/" + self.training_combo.currentText()
        myDL.setCallback(self.callback)
        myDL.inferenceFromFile(dataset)

    def callback(self, arg: Classification.Payload):
        event = arg.event
        features = arg.features

        if event == Classification.Event.inference_result:
            self.card(features)

    def card(self, features: dict):
        file_name = None
        label = None
        pred_class = None
        pred_score = None

        # Extract values
        for key, item in features.items():
            match key:
                case Classification.Feature.filename:
                    file_name = item
                case Classification.Feature.label:
                    label = item
                case Classification.Feature.pred_class:
                    pred_class = item
                case Classification.Feature.pred_score:
                    pred_score = item

        # Store result
        self.predictions_cache.append({
            "file_name": file_name,
            "label": label,
            "pred_class": pred_class,
            "pred_score": pred_score
        })

        # Refresh class selector when new prediction comes in
        self.update_class_selector()

        # Create and add card to grid
        card_widget = self.create_prediction_frame(file_name, label, pred_class, pred_score)
        index = len(self.predictions_cache) - 1
        row = index // 6
        col = index % 6
        self.grid_layout.addWidget(card_widget, row, col)

    def create_prediction_frame(self, file_name, label, pred_class, pred_score):
        frame = QFrame()
        frame.setFixedSize(180, 220)
        # frame.setStyleSheet("""
        #     QFrame {
        #         border: 2px solid black;
        #         border-radius: 10px;   /* rounded corners */
        #         background-color: white;
        #     }
        # """)

        layout = QVBoxLayout(frame)

        # --- Show Image ---
        if file_name and os.path.exists(file_name):
            pixmap = QPixmap(file_name)
            pixmap = pixmap.scaled(120, 120, Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
            img_label = QLabel()
            img_label.setPixmap(pixmap)
            img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(img_label)

        # --- Show Info ---
        lbl_label = QLabel(f"Class: {label}")
        lbl_pred = QLabel(f"Predicted: {pred_class}")
        lbl_score = QLabel(f"Confidence: {pred_score:.2f}")

        for w in (lbl_label, lbl_pred, lbl_score):
            w.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(w)

        frame.setLayout(layout)
        return frame

    def update_class_selector(self):
        labels = sorted(set(pred["label"] for pred in self.predictions_cache))
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        self.class_combo.addItem("All Classes")
        self.class_combo.addItems(labels)
        self.class_combo.blockSignals(False)

    def on_start_button_click(self):
        selected_training = self.training_combo.currentText()
        if not selected_training:
            QMessageBox.warning(self, "Warning", "Please select a training.")
            return

        eval_folder = os.path.join(selected_training, "Inference")

        if not os.path.exists(eval_folder):
            QMessageBox.critical(self, "Error", f"No evaluation folder found in:\n{eval_folder}")
            return

        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
        file_paths = []

        # Walk through subfolders
        for root, dirs, files in os.walk(eval_folder):
            for f in files:
                if f.lower().endswith(image_extensions):
                    file_paths.append(os.path.join(root, f))

        if not file_paths:
            QMessageBox.information(self, "No Images", f"No image files found in:\n{eval_folder}")
            return

        self.current_file_paths = file_paths

    def on_class_selected(self, label):
        # Clear existing items
        for i in reversed(range(self.grid_layout.count())):
            widget = self.grid_layout.itemAt(i).widget()
            if widget:
                widget.setParent(None)

        # Rebuild grid with filtered predictions
        row, col = 0, 0
        for pred in self.predictions_cache:
            if label == "All Classes" or pred["label"] == label:
                frame = self.create_prediction_frame(
                    pred["file_name"],
                    pred["label"],
                    pred["pred_class"],
                    pred["pred_score"]
                )
                self.grid_layout.addWidget(frame, row, col)
                col += 1
                if col >= 6:
                    col = 0
                    row += 1
