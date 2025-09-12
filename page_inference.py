import sys
import os
import json
import traceback
import numpy as np
import cv2
import shutil

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QListWidget, QComboBox, QPushButton,
    QFileDialog, QMessageBox, QScrollArea, QGridLayout, QFrame, QStackedWidget
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtChart import QChart, QChartView, QLineSeries, QValueAxis
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array


class EvaluationSignals(QObject):
    update_display = pyqtSignal(str)


class InferencePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.predictions_cache = []
        self.current_file_paths = []
        self.signals = EvaluationSignals()

        self.class_combo = QComboBox()
        self.training_combo = QComboBox()
        self.grid_layout = QGridLayout()

        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)

        training_row = QHBoxLayout()
        training_label = QLabel("Select Training:")
        training_label.setStyleSheet("font-size: 14px; color: white;")
        training_row.addWidget(training_label)

        self.training_combo.addItems(get_available_trainings())
        self.training_combo.setStyleSheet("background-color: #2e2e2e; color: white; padding: 4px;")
        self.training_combo.setMinimumWidth(150)
        self.training_combo.currentIndexChanged.connect(self.handle_training_changed)
        training_row.addWidget(self.training_combo)
        training_row.addStretch()

        layout.addLayout(training_row)

        controls = QHBoxLayout()
        class_label = QLabel("Filter by class:")
        class_label.setStyleSheet("color: white;")
        controls.addWidget(class_label)

        self.class_combo.addItem("All Classes")
        self.class_combo.setStyleSheet("QComboBox { min-width: 120px; }")
        self.class_combo.currentIndexChanged.connect(lambda: self.display_predictions(self.class_combo.currentText()))
        controls.addWidget(self.class_combo)
        controls.addStretch()

        eval_button = QPushButton("Evaluate Images")
        eval_button.setStyleSheet("""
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
        eval_button.clicked.connect(self.on_start_button_click)
        controls.addWidget(eval_button)
        layout.addLayout(controls)

        self.refresh_split_list()

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("background: transparent; border: none;")

        image_container = QWidget()
        self.grid_layout.setSpacing(15)
        self.grid_layout.setContentsMargins(5, 5, 5, 5)
        self.grid_layout.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        image_container.setLayout(self.grid_layout)

        scroll_area.setWidget(image_container)
        layout.addWidget(scroll_area)

    def clear_grid_layout(self):
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def display_predictions(self, predicted_class):
        self.clear_grid_layout()
        row, col = 0, 0
        for entry in self.predictions_cache:
            if predicted_class == "All Classes" or entry['label'] == predicted_class:
                frame = self.create_prediction_frame(
                    entry['img_rgb'],
                    entry['label'],
                    entry['confidence'],
                    entry['file_name']
                )
                self.grid_layout.addWidget(frame, row, col)
                col += 1
                if col >= 5:
                    col = 0
                    row += 1

    def create_prediction_frame(self, img_rgb, predicted_label, confidence, file_name):
        height, width, _ = img_rgb.shape
        bytes_per_line = 3 * width
        q_img = QImage(img_rgb.tobytes(), width, height, bytes_per_line, QImage.Format_RGB888)

        thumb_label = QLabel()
        thumb_label.setPixmap(QPixmap.fromImage(q_img).scaled(224, 224, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        thumb_label.setFixedSize(224, 224)

        text_label = QLabel(
            f"Name : {os.path.splitext(file_name)[0]}\nClass : {predicted_label}\nScore : {confidence:.2%}")
        text_label.setStyleSheet("color: white; font-size: 14px;")
        text_label.setAlignment(Qt.AlignCenter)

        container = QVBoxLayout()
        frame = QFrame()
        frame.setStyleSheet("""
            QFrame {
                background-color: #2e2e2e;
                border-radius: 4px;
                border: 1px solid #444;
            }
            QFrame:hover {
                border: 1px solid #0078D7;
            }
        """)
        frame.setLayout(container)
        frame.setFixedSize(285, 300)
        container.addWidget(thumb_label, alignment=Qt.AlignCenter)
        container.addWidget(text_label, alignment=Qt.AlignCenter)
        return frame

    def on_start_button_click(self):
        selected_training = self.training_combo.currentText()
        if not selected_training:
            QMessageBox.warning(self, "Warning", "Please select a training.")
            return

        eval_folder = os.path.join("training", selected_training, "evaluation")
        if not os.path.exists(eval_folder):
            QMessageBox.critical(self, "Error", f"No evaluation folder found in:\n{eval_folder}")
            return

        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp')
        file_paths = [
            os.path.join(eval_folder, f)
            for f in os.listdir(eval_folder)
            if f.lower().endswith(image_extensions)
        ]

        if not file_paths:
            QMessageBox.information(self, "No Images", f"No image files found in:\n{eval_folder}")
            return

        self.current_file_paths = file_paths
        self.evaluate_images(selected_training, file_paths)

    def handle_training_changed(self):
        selected_training = self.training_combo.currentText()
        if self.current_file_paths:
            self.evaluate_images(selected_training, self.current_file_paths)

    def evaluate_images(self, training_name, file_paths):
        if not training_name or not file_paths:
            return

        try:
            self.predictions_cache = []
            model_path = os.path.join("training", training_name, "model.h5")
            label_map_path = os.path.join("training", training_name, "label_map.json")

            if not os.path.exists(model_path):
                QMessageBox.critical(self, "Error", f"Model not found at:\n{model_path}")
                return

            model = load_model(model_path)
            with open(label_map_path, "r") as f:
                label_data = json.load(f)

            class_names = label_data.get("class_labels", list(label_data.values()))
            unique_labels = set()

            eval_folder = self.create_incremental_eval_folder()

            for file_path in file_paths:
                img = cv2.imread(file_path)
                if img is None:
                    continue

                cropped_images = [img] if "localization_cropped" in file_path.lower() or (
                        img.shape[0] < 300 and img.shape[1] < 300) else []
                if not cropped_images:
                    continue

                for i, cropped_img in enumerate(cropped_images):
                    try:
                        img_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
                        img_resized = cv2.resize(img_rgb, (224, 224))
                        img_array = img_to_array(img_resized)
                        img_array = np.expand_dims(img_array, axis=0) / 255.0

                        prediction = model.predict(img_array)
                        predicted_index = np.argmax(prediction)
                        confidence = np.max(prediction)

                        predicted_label = class_names[predicted_index] if confidence >= 0.6 and predicted_index < len(
                            class_names) else "Unknown"

                        if predicted_label == "Unknown":
                            continue

                        unique_labels.add(predicted_label)

                        class_folder = os.path.join(eval_folder, predicted_label)
                        os.makedirs(class_folder, exist_ok=True)
                        filename = os.path.basename(file_path).split('.')[0]
                        save_path = os.path.join(class_folder, f"{filename}_obj{i + 1}.png")
                        cv2.imwrite(save_path, cropped_img)

                        self.predictions_cache.append({
                            'label': predicted_label,
                            'img_rgb': img_rgb,
                            'confidence': confidence,
                            'file_name': os.path.basename(file_path)
                        })

                    except Exception as img_error:
                        print(f"Error processing object {i} from {file_path}: {img_error}")

            self.class_combo.blockSignals(True)
            self.class_combo.clear()
            self.class_combo.addItem("All Classes")
            if not unique_labels:
                unique_labels = ["Unknown"]
            self.class_combo.addItems(sorted(unique_labels))
            self.class_combo.blockSignals(False)
            self.class_combo.setCurrentIndex(0)
            self.display_predictions("All Classes")

        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Evaluation failed:\n{str(e)}")

    def create_incremental_eval_folder(self, base="evaluation"):
        os.makedirs(base, exist_ok=True)
        i = 1
        while True:
            folder_name = f"evaluation_{i:03d}"
            full_path = os.path.join(base, folder_name)
            if not os.path.exists(full_path):
                os.makedirs(full_path)
                return full_path
            i += 1

    def refresh_split_list(self):
        self.training_combo.clear()
        splits = get_available_trainings()
        self.training_combo.addItems(splits)
        if splits:
            self.training_combo.setCurrentIndex(0)  # select the newest split

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_split_list()


def get_available_trainings():
    if not os.path.exists("training"):
        os.makedirs("training")
        return []

    valid_trainings = []
    for tname in os.listdir("training"):
        training_path = os.path.join("training", tname)
        if os.path.isdir(training_path):
            required_files = ['model.h5', 'label_map.json']
            if all(os.path.exists(os.path.join(training_path, f)) for f in required_files):
                valid_trainings.append(tname)

    valid_trainings.sort(key=lambda x: os.path.getmtime(os.path.join("training", x)), reverse=True)
    return valid_trainings