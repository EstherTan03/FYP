# classification_page.py
import json
import os
import random
import shutil
import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QStackedWidget, QSlider, QLabel, QTableWidget, QTableWidgetItem,
    QLineEdit, QGroupBox, QGridLayout, QHeaderView, QMessageBox, QFileDialog
)
from PyQt5.QtCore import Qt

from page_generate_dataset import get_current_session_folder

# Globals
datasets = {}
label_map = {}
main_stack = None


class ClassificationPage(QWidget):
    def __init__(self, navigate_callback, parent=None):
        super().__init__(parent)
        self.navigate_callback = navigate_callback
        self.datasets = {}
        self.label_map = {}
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)

        # Split name
        self.split_name_field = QLineEdit(self.get_next_split_name())
        self.split_name_field.setReadOnly(True)
        self.split_name_field.setStyleSheet("background-color: #2e2e2e; color: white;")

        top_layout = QHBoxLayout()
        top_layout.addWidget(QLabel("Split Name"))
        top_layout.addWidget(self.split_name_field)
        top_layout.addStretch()

        import_btn = QPushButton("Add Dataset")
        localize_btn = QPushButton("Add from Localization")
        self.delete_btn = QPushButton("Delete Table")

        top_layout.addWidget(import_btn)
        top_layout.addWidget(localize_btn)
        top_layout.addWidget(self.delete_btn)
        layout.addLayout(top_layout)

        # Table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Class Name", "Training", "Validation", "Evaluation", "Total"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setStyleSheet("""
            QHeaderView::section {
                background-color: #444;
                color: white;
                padding: 4px;
                font-weight: bold;
                border: 1px solid #222;
            }
            QTableWidget {
                gridline-color: #666;
                background-color: #2e2e2e;
                color: white;
                selection-background-color: #444;
                selection-color: white;
            }
        """)
        layout.addWidget(self.table)

        # Sliders
        self.training_slider = QSlider(Qt.Horizontal)
        self.training_slider.setRange(0, 100)
        self.training_slider.setValue(70)
        self.training_label = QLabel("70%")

        self.validation_slider = QSlider(Qt.Horizontal)
        self.validation_slider.setRange(0, 100)
        self.validation_slider.setValue(15)
        self.validation_label = QLabel("15%")

        self.evaluation_slider = QSlider(Qt.Horizontal)
        self.evaluation_slider.setRange(0, 100)
        self.evaluation_slider.setValue(15)
        self.evaluation_slider.setEnabled(False)
        self.evaluation_label = QLabel("15%")

        sliders = QGroupBox()
        slider_layout = QGridLayout()
        slider_layout.addWidget(QLabel("Training %"), 0, 0)
        slider_layout.addWidget(self.training_slider, 0, 1)
        slider_layout.addWidget(self.training_label, 0, 2)

        slider_layout.addWidget(QLabel("Validation %"), 1, 0)
        slider_layout.addWidget(self.validation_slider, 1, 1)
        slider_layout.addWidget(self.validation_label, 1, 2)

        slider_layout.addWidget(QLabel("Evaluation %"), 2, 0)
        slider_layout.addWidget(self.evaluation_slider, 2, 1)
        slider_layout.addWidget(self.evaluation_label, 2, 2)

        sliders.setLayout(slider_layout)
        layout.addWidget(sliders)

        # Create split
        create_btn = QPushButton("Create Split")
        layout.addWidget(create_btn)

        # Signals
        import_btn.clicked.connect(self.add_dataset)
        localize_btn.clicked.connect(self.add_from_localization)
        self.delete_btn.clicked.connect(self.clear_table)
        create_btn.clicked.connect(self.create_split)

        self.training_slider.valueChanged.connect(self.on_slider_changed)
        self.validation_slider.valueChanged.connect(self.on_slider_changed)

    def get_next_split_name(self):
        split_dir = "split"
        os.makedirs(split_dir, exist_ok=True)
        existing = [d for d in os.listdir(split_dir) if d.startswith("Split_")]
        nums = [int(d.replace("Split_", "")) for d in existing if d.replace("Split_", "").isdigit()]
        next_num = max(nums) + 1 if nums else 1
        return f"Split_{next_num:03d}"

    def update_table(self):
        self.table.setRowCount(0)
        self.label_map.clear()
        class_image_counts = {}

        for dataset in self.datasets.values():
            path = dataset["path"]
            class_name = os.path.basename(path.rstrip("/\\"))
            image_paths = [os.path.join(path, f) for f in os.listdir(path)
                           if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png'))]
            if image_paths:
                self.label_map[class_name] = image_paths
                class_image_counts[class_name] = len(image_paths)

        training_pct = self.training_slider.value() / 100
        validation_pct = self.validation_slider.value() / 100

        for row_index, (class_name, total_images) in enumerate(class_image_counts.items()):
            training = int(total_images * training_pct)
            validation = int(total_images * validation_pct)
            evaluation = total_images - training - validation

            self.table.insertRow(row_index)
            self.table.setItem(row_index, 0, QTableWidgetItem(class_name))
            self.table.setItem(row_index, 1, QTableWidgetItem(str(training)))
            self.table.setItem(row_index, 2, QTableWidgetItem(str(validation)))
            self.table.setItem(row_index, 3, QTableWidgetItem(str(evaluation)))
            self.table.setItem(row_index, 4, QTableWidgetItem(str(total_images)))

    def add_dataset(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Dataset Folder")
        if folder:
            name = os.path.basename(folder.rstrip("/\\"))
            original_name = name
            i = 1
            while name in self.datasets:
                name = f"{original_name}_{i}"
                i += 1
            self.datasets[name] = {"path": folder}
            self.split_name_field.setText(self.get_next_split_name())
            self.update_table()
            self.delete_btn.setEnabled(True)

    def add_from_localization(self):
        session_folder = get_current_session_folder()
        if not session_folder or not os.path.exists(session_folder):
            QMessageBox.warning(self, "Error", "No valid cropped image folder found.")
            return

        found = False
        for class_name in os.listdir(session_folder):
            class_path = os.path.join(session_folder, class_name)
            if os.path.isdir(class_path) and class_name not in self.datasets:
                self.datasets[class_name] = {"path": class_path}
                found = True

        if not found:
            QMessageBox.information(self, "No New Data", "No new classes found from localization.")
        self.update_table()
        self.delete_btn.setEnabled(True)

    def clear_table(self):
        self.table.setRowCount(0)
        self.datasets.clear()
        self.label_map.clear()

    def on_slider_changed(self):
        total = self.training_slider.value() + self.validation_slider.value()
        if total > 100:
            if self.training_slider.isSliderDown():
                self.validation_slider.setValue(100 - self.training_slider.value())
            else:
                self.training_slider.setValue(100 - self.validation_slider.value())

        evaluation = 100 - self.training_slider.value() - self.validation_slider.value()
        self.evaluation_slider.setValue(evaluation)

        self.training_label.setText(f"{self.training_slider.value()}%")
        self.validation_label.setText(f"{self.validation_slider.value()}%")
        self.evaluation_label.setText(f"{evaluation}%")

        self.update_table()

    def create_split(self):
        if not self.label_map:
            QMessageBox.warning(self, "Missing Data", "No dataset found. Please add a dataset before splitting.")
            return

        split_name = self.split_name_field.text()
        output_root = os.path.join("split", split_name)
        training_pct = self.training_slider.value() / 100
        validation_pct = self.validation_slider.value() / 100

        label_map_json = {
            "class_indices": {},
            "class_labels": [],
            "num_classes": len(self.label_map)
        }

        for class_idx, (class_name, images) in enumerate(self.label_map.items()):
            random.shuffle(images)
            n = len(images)
            train_n = int(n * training_pct)
            val_n = int(n * validation_pct)

            split_sets = {
                "training": images[:train_n],
                "validation": images[train_n:train_n + val_n],
                "evaluation": images[train_n + val_n:]
            }

            label_map_json["class_indices"][class_name] = class_idx
            label_map_json["class_labels"].append(class_name)

            for split, img_list in split_sets.items():
                class_dir = os.path.join(output_root, split, class_name)
                os.makedirs(class_dir, exist_ok=True)
                for img in img_list:
                    shutil.copy(img, os.path.join(class_dir, os.path.basename(img)))

        label_map_path = os.path.join(output_root, "label_map.json")
        with open(label_map_path, 'w') as f:
            json.dump(label_map_json, f, indent=2)

        QMessageBox.information(self, "Split Created", f"Split saved to {output_root}")
        self.navigate_callback("training")

    """def open_training_page(self):
        from page_training import TrainingPage
        training_page = TrainingPage()
        main_window = self.window()

        if hasattr(main_window, 'content_layout'):
            # Clear current content area
            while main_window.content_layout.count():
                item = main_window.content_layout.takeAt(0)
                widget = item.widget()
                if widget:
                    widget.deleteLater()
            # Add new page
            main_window.content_layout.addWidget(training_page)


def has_cropped_images():
    session_folder = get_current_session_folder()
    print("SESSION FOLDER:", session_folder)

    if not session_folder or not os.path.exists(session_folder):
        print("Session folder does not exist.")
        return False

    try:
        print("Folder contents:", os.listdir(session_folder))
        for class_name in os.listdir(session_folder):
            class_path = os.path.join(session_folder, class_name)
            print("Checking:", class_path)
            if os.path.isdir(class_path):
                files = os.listdir(class_path)
                print("Files inside:", files)
                if any(f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')) for f in files):
                    return True
    except Exception as e:
        print("Error checking session folder:", e)

    print("No valid cropped images found.")
    return False
"""
