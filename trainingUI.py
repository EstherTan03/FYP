import json
import os
import random
import shutil

from PyQt6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPainter, QColor
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QSplitter, QTableWidget, QHeaderView,
    QGridLayout, QFileDialog, QMessageBox, QTableWidgetItem
)

from generate_datasetUI import get_current_session_folder, recipe_dir

import Classification

myDL = Classification.MyDeepLearning()

def get_available_trainings():
    if not os.path.exists("training"):
        os.makedirs("training")
        return []
    return [f for f in os.listdir("training") if os.path.isdir(os.path.join("training", f))]


def get_available_splits():
    if not os.path.exists("split"):
        os.makedirs("split")
        return []

    # Get all split folders with their creation times
    splits = []
    for f in os.listdir("split"):
        split_path = os.path.join("split", f)
        if os.path.isdir(split_path):
            ctime = os.path.getctime(split_path)
            splits.append((f, ctime))

    # Sort by creation time (newest first)
    splits.sort(key=lambda x: x[1], reverse=True)

    # Return just the sorted names
    return [split[0] for split in splits]


class TrainingPage(QWidget):
    def __init__(self):
        super().__init__()

        self.label_map = {}
        self.datasets = {}
        myDL.setCallback(self.callback)

        self.training_name = None
        self.right_splitter = None

        # Store data here
        self.epochs = []
        self.train_loss_values = []
        self.valid_loss_values = []

        self.setStyleSheet("background-color: #1e1e1e; color: white;")

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        self.right_splitter = QSplitter(Qt.Orientation.Vertical)

        # === Config Panel ===
        config_panel = QWidget()
        config_layout = QVBoxLayout(config_panel)

        # --- Parameters ---
        grid = QHBoxLayout()
        left_config = QVBoxLayout()
        right_config = QVBoxLayout()

        # --- Classification --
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

        top_layout.addWidget(import_btn)
        top_layout.addWidget(localize_btn)
        left_config.addLayout(top_layout)

        # Table
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Class Name", "Training", "Validation", "Inference", "Total"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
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
        left_config.addWidget(self.table)

        # Create split
        create_btn = QPushButton("Create Split")
        left_config.addWidget(create_btn)

        # Signals
        import_btn.clicked.connect(lambda: self.add_dataset())
        localize_btn.clicked.connect(lambda: self.add_from_localization())
        create_btn.clicked.connect(lambda: self.create_split())

        # --- Training Name ---
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Training Name:"))
        self.training_name = QLineEdit("Training_" + str(len(get_available_trainings()) + 1).zfill(3))
        self.training_name.setStyleSheet("background-color: #252526; color: white;")
        name_row.addWidget(self.training_name)
        right_config.addLayout(name_row)

        # --- Split Dropdown ---
        split_row = QHBoxLayout()
        split_row.addWidget(QLabel("Split:"))
        self.split_combo = QComboBox()
        self.split_combo.addItems(get_available_splits())
        # self.split_combo.addItems([r"Dataset", r"Dataset2"])
        self.split_combo.setStyleSheet("background-color: #252526; color: white;")
        split_row.addWidget(self.split_combo)
        right_config.addLayout(split_row)

        # --- Model Dropdown ---
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems([name[0] + name[1:] for name in Classification.Model.names])
        # self.model_combo.addItems(["mobileNetV3", "efficientNetV2"])
        self.model_combo.setStyleSheet("background-color: #252526; color: white;")
        model_row.addWidget(self.model_combo)
        right_config.addLayout(model_row)

        # --- Epoch ---
        epoch_row = QHBoxLayout()
        epoch_row.addWidget(QLabel("Epoch:"))
        self.epoch_input = QSpinBox()
        self.epoch_input.setRange(1, 500)
        self.epoch_input.setValue(10)
        epoch_row.addWidget(self.epoch_input)
        right_config.addLayout(epoch_row)

        # --- Learning Rate ---
        lr_row = QHBoxLayout()
        lr_row.addWidget(QLabel("Learning Rate:"))
        self.lr_input = QDoubleSpinBox()
        self.lr_input.setRange(0.000001, 1.0)
        self.lr_input.setDecimals(6)
        self.lr_input.setValue(0.0001)
        lr_row.addWidget(self.lr_input)
        right_config.addLayout(lr_row)

        # Layouts
        grid.addLayout(left_config)
        grid.addSpacing(10)
        grid.addLayout(right_config)
        config_layout.addLayout(grid)

        # place in left_config at bottom-left
        right_config.addStretch()  # pushes button to bottom

        # === Add text box above buttons ===
        # status text (no outline box)
        self.status_label = QLabel("Training status will appear here...")
        right_config.addWidget(self.status_label)

        start_layout = QHBoxLayout()

        self.start_btn = QPushButton("Start Training")
        self.stop_btn = QPushButton("Stop")
        self.pause_resume_btn = QPushButton("Pause")

        start_layout.addWidget(self.start_btn)
        start_layout.addWidget(self.stop_btn)
        start_layout.addWidget(self.pause_resume_btn)

        self.start_btn.clicked.connect(self.start_training)
        self.stop_btn.clicked.connect(self.stopButtonClicked)
        self.pause_resume_btn.clicked.connect(self.pauseButtonClicked)

        start_layout.addStretch()  # keeps it in left corner

        right_config.addLayout(start_layout)

        self.right_splitter.addWidget(config_panel)

        # === Charts Area ===
        chart_holder = QWidget()
        chart_holder_layout = QGridLayout(chart_holder)
        chart_holder_layout.setContentsMargins(0, 0, 0, 0)
        chart_holder_layout.setSpacing(0)

        # === Chart Setup ===
        self.train_loss = QLineSeries()
        self.train_loss.setName("Training Loss")
        self.train_loss.setColor(QColor("blue"))

        self.valid_loss = QLineSeries()
        self.valid_loss.setName("Validation Loss")
        self.valid_loss.setColor(QColor("orange"))

        chart = QChart()
        chart.addSeries(self.train_loss)
        chart.addSeries(self.valid_loss)
        chart.setTitle("")  # Hide title
        chart.legend().setVisible(False)

        # Axes
        self.axis_x = QValueAxis()
        self.axis_x.setTitleText("Epoch")
        self.axis_x.setLabelFormat("%d")
        chart.addAxis(self.axis_x, Qt.AlignmentFlag.AlignBottom)
        self.train_loss.attachAxis(self.axis_x)
        self.valid_loss.attachAxis(self.axis_x)

        self.axis_y = QValueAxis()
        self.axis_y.setTitleText("Loss")
        self.axis_y.setLabelFormat("%.4f")
        chart.addAxis(self.axis_y, Qt.AlignmentFlag.AlignLeft)
        self.train_loss.attachAxis(self.axis_y)
        self.valid_loss.attachAxis(self.axis_y)

        chart_view = QChartView(chart)
        chart_view.setRenderHint(QPainter.RenderHint.Antialiasing)

        # === Custom Legend Widget (Vertical, Top-Right) ===
        legend_widget = QWidget()
        legend_layout = QVBoxLayout(legend_widget)
        legend_layout.setContentsMargins(0, 10, 10, 0)
        legend_layout.setSpacing(5)
        legend_widget.setStyleSheet("""
            background-color: rgba(255, 255, 255, 0);
            border-radius: 5px;
            color: black;
        """)

        # Training key
        train_row = QWidget()
        train_layout = QHBoxLayout(train_row)
        train_layout.setContentsMargins(0, 0, 0, 0)
        train_layout.setSpacing(5)
        train_color = QLabel()
        train_color.setFixedSize(15, 15)
        train_color.setStyleSheet("background-color: blue; border-radius: 3px;")
        train_label = QLabel("Training Loss")
        train_layout.addWidget(train_color)
        train_layout.addWidget(train_label)

        # Validation key
        val_row = QWidget()
        val_layout = QHBoxLayout(val_row)
        val_layout.setContentsMargins(0, 0, 0, 0)
        val_layout.setSpacing(5)
        val_color = QLabel()
        val_color.setFixedSize(15, 15)
        val_color.setStyleSheet("background-color: orange; border-radius: 3px;")
        val_label = QLabel("Validation Loss")
        val_layout.addWidget(val_color)
        val_layout.addWidget(val_label)

        legend_layout.addWidget(train_row)
        legend_layout.addWidget(val_row)

        # === Add to Grid Layout ===
        chart_holder_layout.addWidget(chart_view, 0, 0)
        chart_holder_layout.addWidget(legend_widget, 0, 0,
                                      alignment=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight)

        # Add chart holder to splitter
        self.right_splitter.addWidget(chart_holder)
        self.right_splitter.setSizes([300, 500])
        main_layout.addWidget(self.right_splitter)

    def callback(self, arg: Classification.Payload):
        event = arg.event
        features = arg.features

        if event == Classification.Event.training_results:
            self.plot_chart(features)
            self.status_label.setText("Training...")
        elif event == Classification.Event.training_paused:
            self.pause_resume_btn.setText("Resume")
            self.pause_resume_btn.setStyleSheet("background-color: yellow; color: black;")
        elif event == Classification.Event.training_resumed:
            self.pause_resume_btn.setText("Pause")
            self.pause_resume_btn.setStyleSheet("background-color: blue; color: black;")
            self.status_label.setText("Resume")
        elif event == Classification.Event.process_done:
            self.status_label.setText("Pause")
            for key, item in arg.features.items():
                if key == Classification.Feature.exception:
                    print(f"Message: {item}")
                elif key == Classification.Feature.path:
                    print(f"Path: {item}")

    def plot_chart(self, features: dict):
        epoch = None
        train_loss = None
        valid_loss = None

        # Extract values
        for key, item in features.items():
            match key:
                case Classification.Feature.running_epoch:
                    epoch = item
                case Classification.Feature.train_loss:
                    train_loss = item
                case Classification.Feature.valid_loss:
                    valid_loss = item

        # Append data
        if epoch is not None and train_loss is not None:
            self.epochs.append(epoch)
            self.train_loss_values.append(train_loss)
            self.train_loss.append(epoch, train_loss)

        if epoch is not None and valid_loss is not None:
            self.valid_loss_values.append(valid_loss)
            self.valid_loss.append(epoch, valid_loss)

        # Update X-axis range
        if self.epochs:
            min_epoch = min(self.epochs)
            max_epoch = max(self.epochs) + 5  # small buffer
            self.axis_x.setRange(min_epoch, max_epoch)

        # Update Y-axis range based on both loss values
        all_losses = self.train_loss_values + self.valid_loss_values
        if all_losses:
            min_loss = min(all_losses)
            max_loss = max(all_losses)
            if min_loss == max_loss:
                max_loss += 0.01  # avoid flat line
            self.axis_y.setRange(min_loss, max_loss)

        QApplication.processEvents()

    def start_training(self):
        self.status_label.setText("Wait for the setup")
        split_name = "split/" + self.split_combo.currentText()
        if not myDL.createModel(split_name, self.model_combo.currentText(),
                                int(self.epoch_input.text()), float(self.lr_input.text())):
            print("cannot work")
        else:
            myDL.createModel(split_name, self.model_combo.currentText(),
                             int(self.epoch_input.text()), float(self.lr_input.text()))

    def pauseButtonClicked(self):
        try:
            epoch = int(self.epoch_input.text())
            if not myDL.pauseResume(epoch):
                print("Message: Training is not started.")
        except ValueError:
            if not myDL.pauseResume():
                print("Message: Training is not started.")

    def stopButtonClicked(self):
        self.status_label.setText("Done")
        self.stop_btn.setStyleSheet("background-color: red; color: black;")

        training_name = self.training_name.text().strip()
        if not training_name:
            training_name = "Training_" + str(len(get_available_trainings()) + 1).zfill(3)

        # --- Save into training folder ---
        training_dir = os.path.join("training", training_name)
        os.makedirs(training_dir, exist_ok=True)
        model_path = os.path.join(training_dir, "model_checkpoint")

        myDL.saveModel(model_path)  # save training model here
        print(f"Training model saved at: {model_path}")

        # --- Copy inference folder from split ---
        split_name = self.split_combo.currentText()
        source_inference = os.path.join("split", split_name, "Inference")
        target_inference = os.path.join(training_dir, "Inference")

        if os.path.exists(source_inference):
            if os.path.exists(target_inference):
                shutil.rmtree(target_inference)  # remove old if exists
            shutil.copytree(source_inference, target_inference)
            print(f"Inference folder copied to: {target_inference}")
        else:
            print(f"Message: Folder named 'Inference' was not found in split/{split_name}")

        if not myDL.endTraining():
            print("Message: Training is not started.")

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

        training_pct = 70 / 100
        validation_pct = 15 / 100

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

    def add_from_localization(self):
        try:
            session_folder = get_current_session_folder()
            if not session_folder or not os.path.exists(session_folder):
                QMessageBox.warning(self, "Error", "No valid cropped image folder found.")
                return

            found = False
            for class_name in os.listdir(session_folder):
                class_path = os.path.join(session_folder, class_name)
                if os.path.isdir(class_path) and class_name not in self.datasets:
                    # Check if folder actually has images
                    if any(f.lower().endswith((".png", ".jpg", ".bmp", ".jpeg")) for f in os.listdir(class_path)):
                        self.datasets[class_name] = {"path": class_path}
                        found = True

            if not found:
                QMessageBox.information(self, "No New Data", "No new classes found from localization.")

            # Call update_table safely in main thread
            QTimer.singleShot(0, self.update_table)

        except Exception as e:
            print("Error in add_from_localization:", e)
            QMessageBox.critical(self, "Crash", str(e))

    def create_split(self):
        if not self.label_map:
            QMessageBox.warning(self, "Missing Data", "No dataset found. Please add a dataset before splitting.")
            return

        split_name = self.split_name_field.text()
        output_root = os.path.join("split", split_name)
        training_pct = 70 / 100
        validation_pct = 15 / 100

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
                "Train": images[:train_n],
                "Validate": images[train_n:train_n + val_n],
                "Inference": images[train_n + val_n:]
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

        # Save label_map.json inside the latest recipe folder
        latest_path = recipe_dir()
        label_map_path = os.path.join(latest_path, "label_map.json")

        with open(label_map_path, 'w') as f:
            json.dump(label_map_json, f, indent=2)

        QMessageBox.information(self, "Split Created", f"Split saved to {output_root}")

        # --- **Fix: update split name field and combo box** ---
        self.split_name_field.setText(self.get_next_split_name())  # update for next split
        self.split_combo.clear()
        self.split_combo.addItems(get_available_splits())
        self.split_combo.setCurrentText(split_name)  # optionally select the one just created

    def get_next_split_name(self):
        split_dir = "split"
        os.makedirs(split_dir, exist_ok=True)
        existing = [d for d in os.listdir(split_dir) if d.startswith("Split_")]
        nums = [int(d.replace("Split_", "")) for d in existing if d.replace("Split_", "").isdigit()]
        next_num = max(nums) + 1 if nums else 1
        return f"Split_{next_num:03d}"
