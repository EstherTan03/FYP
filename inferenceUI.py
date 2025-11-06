import os

from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton,
    QMessageBox, QScrollArea, QGridLayout, QFrame
)
from PyQt6.QtCore import QTimer

import Classification

from trainingUI import myDL

from functional_testing import _export_inference_report

def get_available_trainings():
    if not os.path.exists("training"):
        os.makedirs("training")
        return []

    # Get all training folders with their creation times
    trainings = []
    for f in os.listdir("training"):
        training_path = os.path.join("training", f)
        if os.path.isdir(training_path):
            ctime = os.path.getctime(training_path)
            trainings.append((f, ctime))

    # Sort by creation time (newest first)
    trainings.sort(key=lambda x: x[1], reverse=True)

    # Return just the sorted names
    return [t[0] for t in trainings]

class EvaluationSignals(QObject):
    update_display = pyqtSignal(str)


class InferencePage(QWidget):
    def __init__(self):
        super().__init__()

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
        training_label.setStyleSheet("font-size: 14px; ")
        training_row.addWidget(training_label)

        self.training_combo.addItems(get_available_trainings())
        self.training_combo.setStyleSheet(" padding: 4px;")
        self.training_combo.setMinimumWidth(150)
        training_row.addWidget(self.training_combo)
        training_row.addStretch()

        layout.addLayout(training_row)

        controls = QHBoxLayout()
        class_label = QLabel("Filter by class:")
        controls.addWidget(class_label)

        self.update_class_selector()
        self.class_combo.setStyleSheet("QComboBox { min-width: 120px; }")
        self.class_combo.currentTextChanged.connect(self.on_class_selected)
        controls.addWidget(self.class_combo)
        controls.addStretch()

        inf_button = QPushButton("Inference Images")
        inf_button.setStyleSheet("""
            QPushButton {
                padding: 8px 16px;
                border-radius: 4px;
                min-width: 120px;
                background-color: #0078D7;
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
        self.last_trainings = get_available_trainings()
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self.auto_refresh_trainings)
        self.refresh_timer.start(5000)  # check every 5 seconds

    def auto_refresh_trainings(self):
        current = get_available_trainings()
        if current != self.last_trainings:  # only refresh if changed
            self.training_combo.clear()
            self.training_combo.addItems(current)
            self.last_trainings = current
            print("🔁 Training list refreshed automatically.")

    def inference_button(self):
        self.dataset = "training/" + self.training_combo.currentText()
        myDL.setCallback(self.callback)
        myDL.inferenceFromFile(self.dataset)

        # immediately export confusion_matrix.png + csv + json
        _export_inference_report(self.dataset)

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
        # OUTER CARD WITH BORDER
        frame = QFrame()
        frame.setObjectName("card")
        frame.setStyleSheet("""
            #card {
                border: 2px solid black;
                border-radius: 10px;
                background-color: white;
            }
            /* ensure inner widgets have NO borders */
            #card QLabel, #card QFrame {
                border: none;
                background: transparent;
            }
        """)
        frame.setFixedSize(180, 220)

        layout = QVBoxLayout(frame)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Image (no inner frame)
        if file_name and os.path.exists(file_name):
            pixmap = QPixmap(file_name).scaled(
                120, 120,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            img_label = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
            img_label.setPixmap(pixmap)
            layout.addWidget(img_label, alignment=Qt.AlignmentFlag.AlignCenter)

        # Info (plain labels, no borders)
        lbl_label = QLabel(f"Class: {label}", alignment=Qt.AlignmentFlag.AlignCenter)
        lbl_pred = QLabel(f"Predicted: {pred_class}", alignment=Qt.AlignmentFlag.AlignCenter)
        lbl_score = QLabel(f"Confidence: {pred_score:.2f}", alignment=Qt.AlignmentFlag.AlignCenter)

        for w in (lbl_label, lbl_pred, lbl_score):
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

