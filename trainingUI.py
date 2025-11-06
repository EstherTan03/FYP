import json
import os
import random
import shutil

from PyQt6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PyQt6.QtCore import Qt, QTimer, QDateTime
from PyQt6.QtGui import QPainter, QColor
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QComboBox, QSpinBox, QDoubleSpinBox, QSplitter, QTableWidget, QHeaderView,
    QGridLayout, QFileDialog, QMessageBox, QTableWidgetItem
)
import NVD
from generate_datasetUI import get_current_session_folder, recipe_dir

import Classification

myDL = Classification.MyDeepLearning()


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

        self.is_training = False
        self.label_map = {}
        self.datasets = {}
        myDL.setCallback(self.callback)
        NVD.NVD(callback=self.metric_cb)
        self.perf_log_path = None
        self._perf_header_written = False
        self.training_name = None
        self.right_splitter = None

        # Store data here
        self.epochs = []
        self.train_loss_values = []
        self.valid_loss_values = []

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
        name_row.addWidget(self.training_name)
        right_config.addLayout(name_row)

        # --- Split Dropdown ---
        split_row = QHBoxLayout()
        split_row.addWidget(QLabel("Split:"))
        self.split_combo = QComboBox()
        self.split_combo.addItems(get_available_splits())
        # self.split_combo.addItems([r"Dataset", r"Dataset2"])
        split_row.addWidget(self.split_combo)
        right_config.addLayout(split_row)

        # --- Model Dropdown ---
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems([name[0] + name[1:] for name in Classification.Model.names])
        # self.model_combo.addItems(["mobileNetV3", "efficientNetV2"])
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

        start_layout = QHBoxLayout()

        self.start_stop_btn = QPushButton("Start Training")
        self.pause_resume_btn = QPushButton("Pause")

        start_layout.addWidget(self.start_stop_btn)
        start_layout.addWidget(self.pause_resume_btn)

        self.start_stop_btn.clicked.connect(self.startStopClicked)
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
                    border-radius: 5px;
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
        self.set_inputs_enabled(True)

    def set_inputs_enabled(self, enabled: bool):
        self.table.setEnabled(enabled)
        self.training_name.setEnabled(enabled)
        self.split_combo.setEnabled(enabled)
        self.model_combo.setEnabled(enabled)
        self.epoch_input.setEnabled(enabled)
        self.lr_input.setEnabled(enabled)

    def callback(self, arg: Classification.Payload):
        event = arg.event
        features = arg.features

        if event == Classification.Event.training_results:
            self.plot_chart(features)
        elif event == Classification.Event.training_paused:
            self.pause_resume_btn.setText("Resume")
            self.pause_resume_btn.setStyleSheet("background-color: yellow; color: black;")
        elif event == Classification.Event.training_resumed:
            self.pause_resume_btn.setText("Pause")
            self.pause_resume_btn.setStyleSheet("background-color: blue; color: black;")
        elif event == Classification.Event.process_done:
            self.start_stop_btn.setText("Stop")
            for key, item in arg.features.items():
                if key == Classification.Feature.exception:
                    print(f"Message: {item}")
                elif key == Classification.Feature.path:
                    print(f"Path: {item}")

    def metric_cb(self, arg):
        features = arg.features
        for key, value in features.items():
            match key:
                case 'sm':
                    print(f"GPU SM: {value}%")
                case 'mem':
                    print(f"GPU Mem: {value}%")

            # --- write simple CSV log while training is active ---
            if self.is_training and self.perf_log_path:
                try:
                    ts = QDateTime.currentMSecsSinceEpoch() / 1000.0
                    if (not self._perf_header_written) or (not os.path.exists(self.perf_log_path)):
                        with open(self.perf_log_path, "w", encoding="utf-8") as f:
                            f.write("timestamp,sm,mem\n")
                        self._perf_header_written = True

                    sm_val = value if key == 'sm' else ''
                    mem_val = value if key == 'mem' else ''
                    with open(self.perf_log_path, "a", encoding="utf-8") as f:
                        f.write(f"{ts},{sm_val},{mem_val}\n")
                except Exception:
                    pass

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

    def startStopClicked(self):
        if not self.is_training:
            # === START ===
            ok = myDL.createModel(
                "split/" + self.split_combo.currentText(),
                self.model_combo.currentText(),
                int(self.epoch_input.text()),
                float(self.lr_input.text())
            )
            # prepare performance log under training/<Training_xxx>/perf_log.csv
            train_dir = os.path.join("training", self.training_name.text().strip())
            os.makedirs(train_dir, exist_ok=True)
            self.perf_log_path = os.path.join(train_dir, "perf_log.csv")
            self._perf_header_written = False

            if not ok:
                QMessageBox.warning(self, "Error", "Unable to start training. Please check your split and parameters.")
                return

            self.is_training = True
            self.set_inputs_enabled(False)
            self.start_stop_btn.setText("Stop")
            self.start_stop_btn.setStyleSheet("background-color: red; color: white;")

        else:
            # === STOP ===
            print("🟥 Stopping training...")

            if not myDL.endTraining():
                print("⚠️ Training is not started or already ended.")
            else:
                print("🧠 Training stop signal sent.")

                # ✅ Wait until training thread ends cleanly
                if hasattr(myDL, "thread") and myDL.thread and myDL.thread.is_alive():
                    print("⏳ Waiting for training thread to finish...")
                    myDL.thread.join()
                    print("✅ Training thread ended.")

            # ✅ Only now, save the model
            print("💾 Attempting to save model...")
            save_ok = myDL.saveModel("myModelCheckpoint")

            if save_ok:
                training_dir = os.path.join("training", self.training_name.text().strip())
                os.makedirs(training_dir, exist_ok=True)

                # === Move model ===
                # gets where Python program is currently running
                src_path = os.path.join(os.getcwd(), "myModelCheckpoint.pth")
                training_path = os.path.join(training_dir, "myModelCheckpoint.pth")

                try:
                    if os.path.exists(src_path):
                        shutil.move(src_path, training_path)
                        print(f"✅ Model moved to: {training_path}")
                    else:
                        print("⚠️ Model file not found after saving.")
                except Exception as e:
                    print(f"❌ Error moving model: {e}")

                # === Copy model to recipe folder ===
                latest_path = recipe_dir()
                os.makedirs(latest_path, exist_ok=True)
                recipe_path = os.path.join(latest_path, "myModelCheckpoint.pth")

                try:
                    if os.path.exists(training_path):
                        shutil.copy(training_path, recipe_path)
                        print(f"📦 Model also copied to recipe folder: {recipe_path}")
                    else:
                        print("⚠️ Model not found in training folder, cannot copy to recipe.")
                except Exception as e:
                    print(f"❌ Error copying model to recipe folder: {e}")

            #  Copy folder from split to training folder
            folders_to_copy = ["Train", "Validate", "Inference"]

            split_name = self.split_combo.currentText()
            split_dir = os.path.join("split", split_name)

            for folder in folders_to_copy:
                src_folder = os.path.join(split_dir, folder)
                dst_folder = os.path.join(training_dir, folder)
                try:
                    if os.path.exists(src_folder):
                        # If destination exists, remove it first
                        if os.path.exists(dst_folder):
                            shutil.rmtree(dst_folder)
                        shutil.copytree(src_folder, dst_folder)
                        print(f"📁 Copied '{folder}' folder to: {dst_folder}")
                    else:
                        print(f"⚠️ '{folder}' folder not found in split directory.")
                except Exception as e:
                    print(f"❌ Error copying '{folder}' folder: {e}")
            else:
                print("⚠️ Model save failed.")

            # close perf logging
            self.perf_log_path = None
            self._perf_header_written = False

            # === Reset UI ===
            self.is_training = False
            self.set_inputs_enabled(True)
            self.start_stop_btn.setText("Start Training")
            self.start_stop_btn.setStyleSheet("")

    def pauseButtonClicked(self):
        try:
            epoch = int(self.epoch_input.text())
            if not myDL.pauseResume(epoch):
                print("Message: Training is not started.")
        except ValueError:
            if not myDL.pauseResume():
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
            inference = total_images - training - validation

            self.table.insertRow(row_index)
            self.table.setItem(row_index, 0, QTableWidgetItem(class_name))
            self.table.setItem(row_index, 1, QTableWidgetItem(str(training)))
            self.table.setItem(row_index, 2, QTableWidgetItem(str(validation)))
            self.table.setItem(row_index, 3, QTableWidgetItem(str(inference)))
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

        # block if just have one class
        class_count = sum(1 for _, imgs in self.label_map.items() if imgs)
        if class_count < 2:
            QMessageBox.warning(
                self,
                "Cannot Create Split",
                "Only one dataset/class detected. Please add at least two classes with images before splitting."
            )
            return
        # block if any class has fewer than 2 images
        for cls, imgs in self.label_map.items():
            if len(imgs) < 2:
                QMessageBox.warning(
                    self,
                    "Insufficient Images",
                    f"Class '{cls}' has fewer than 2 images. Add more images before splitting."
                )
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
        self.split_combo.setCurrentText(split_name)  # select the one just created

    def get_next_split_name(self):
        split_dir = "split"
        os.makedirs(split_dir, exist_ok=True)
        existing = [d for d in os.listdir(split_dir) if d.startswith("Split_")]
        nums = [int(d.replace("Split_", "")) for d in existing if d.replace("Split_", "").isdigit()]
        next_num = max(nums) + 1 if nums else 1
        return f"Split_{next_num:03d}"
