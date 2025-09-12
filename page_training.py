import shutil
import subprocess
import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QMessageBox,
    QListWidget, QComboBox, QSpinBox, QDoubleSpinBox, QSplitter, QSizePolicy, QStackedWidget
)
from PyQt5.QtCore import Qt, QObject, pyqtSignal
from PyQt5.QtChart import QChart, QChartView, QLineSeries, QValueAxis
from PyQt5.QtGui import QPainter, QFont
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import Callback
import matplotlib.pyplot as plt
import json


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


def get_available_trainings():
    if not os.path.exists("training"):
        os.makedirs("training")
        return []
    return [f for f in os.listdir("training") if os.path.isdir(os.path.join("training", f))]


def create_training_list():
    training_list = QListWidget()
    training_list.setStyleSheet("""
        QListWidget {
            background-color: #252526;
            color: #ddd;
            border: 1px solid #333;
            font-size: 12px;
        }
        QListWidget::item {
            padding: 8px;
            border-bottom: 1px solid #333;
        }
        QListWidget::item:hover {
            background-color: #2a2d2e;
        }
    """)
    for training in get_available_trainings():
        training_list.addItem(training)
    return training_list


class LiveTrainingPlotter(QObject):
    update_plot = pyqtSignal(int, float, float)

    def __init__(self, loss_series, val_loss_series, loss_view, val_view):
        super().__init__()
        self.loss_series = loss_series
        self.val_loss_series = val_loss_series
        self.loss_view = loss_view
        self.val_view = val_view
        self.max_loss = 0
        self.update_plot.connect(self.plot_point)

    def plot_point(self, epoch, loss, val_loss):
        self.loss_series.append(epoch, loss)
        self.val_loss_series.append(epoch, val_loss)

        # Update y-axis range if needed
        current_max = max(loss, val_loss)
        if current_max > self.max_loss:
            self.max_loss = current_max * 1

            # Update both charts' y-axis
            for chart_view in [self.loss_view, self.val_view]:
                chart = chart_view.chart()
                axes = chart.axes(Qt.Vertical)
                if axes:
                    axes[0].setRange(0, self.max_loss)

        self.loss_view.chart().update()
        self.val_view.chart().update()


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


def create_charts():

    # Create container widget
    charts_container = QWidget()
    charts_layout = QHBoxLayout(charts_container)

    # Create two charts (loss and validation)
    loss_chart = QChart()
    error_chart = QChart()

    # Create series for each chart
    loss_series = QLineSeries()
    loss_series.setName("Training Loss")
    error_series = QLineSeries()
    error_series.setName("Validation Loss")

    # Add series to charts
    loss_chart.addSeries(loss_series)
    error_chart.addSeries(error_series)

    # Create and configure axes for loss chart
    axis_x_loss = QValueAxis()
    axis_x_loss.setRange(0, 10)
    axis_x_loss.setTitleText("Epoch")
    axis_y_loss = QValueAxis()
    axis_y_loss.setRange(0, 5)
    axis_y_loss.setTitleText("Training Loss")

    loss_chart.addAxis(axis_x_loss, Qt.AlignBottom)
    loss_chart.addAxis(axis_y_loss, Qt.AlignLeft)
    loss_series.attachAxis(axis_x_loss)
    loss_series.attachAxis(axis_y_loss)

    # Create and configure axes for error chart
    axis_x_error = QValueAxis()
    axis_x_error.setRange(0, 10)
    axis_x_error.setTitleText("Epoch")
    axis_y_error = QValueAxis()
    axis_y_error.setRange(0, 5)
    axis_y_error.setTitleText("Validation Loss")

    error_chart.addAxis(axis_x_error, Qt.AlignBottom)
    error_chart.addAxis(axis_y_error, Qt.AlignLeft)
    error_series.attachAxis(axis_x_error)
    error_series.attachAxis(axis_y_error)

    # Configure charts
    loss_chart.setTitle(f"Training Loss VS Epoch")
    error_chart.setTitle(f"Validation Loss VS Epoch")

    for chart in [loss_chart, error_chart]:
        chart.setTheme(QChart.ChartThemeDark)
        chart.setAnimationOptions(QChart.SeriesAnimations)
        chart.legend().setVisible(True)
        chart.legend().setAlignment(Qt.AlignBottom)

    # Create chart views
    loss_view = QChartView(loss_chart)
    loss_view.setRenderHint(QPainter.Antialiasing)
    error_view = QChartView(error_chart)
    error_view.setRenderHint(QPainter.Antialiasing)

    # Add views to container
    charts_layout.addWidget(loss_view)
    charts_layout.addWidget(error_view)

    return charts_container, loss_series, error_series, loss_view, error_view


def on_start_training(
        training_name, split_combo, width_input, height_input,
        epoch_input, batch_input, lr_input, training_list,
        loss_series, error_series, loss_view, error_view, start_btn, self):
    start_btn.setText("Running...")
    start_btn.setEnabled(False)
    QApplication.processEvents()  # 🔁 Forces immediate UI update

    try:
        # Clear previous plot points
        loss_series.clear()
        error_series.clear()

        # Gather parameters
        params = {
            "name": training_name.text(),
            "split": split_combo.currentText(),
            "width": width_input.value(),
            "height": height_input.value(),
            "epochs": epoch_input.value(),
            "batch_size": batch_input.value(),
            "learning_rate": lr_input.value()
        }
        # Update chart axes to match the number of epochs
        loss_chart = loss_view.chart()
        error_chart = error_view.chart()

        # Get the x-axis from each chart and update its range
        for chart in [loss_chart, error_chart]:
            axes = chart.axes(Qt.Horizontal)
            if axes:
                axis = axes[0]
                axis.setRange(0, params["epochs"])

            # Also update y-axis to reasonable default range
            axes = chart.axes(Qt.Vertical)
            if axes:
                axis = axes[0]
                axis.setRange(0, 5)  # Default loss range, will auto-adjust as needed

        if not params["split"]:
            QMessageBox.critical(self, "Error", "Please select a split folder!")
            return

        train_dir = os.path.join("split", params["split"], "training")
        vali_dir = os.path.join("split", params["split"], "validation")
        # eval_dir = os.path.join("split", params["split"], "evaluation")

        if not os.path.exists(train_dir):
            QMessageBox.critical(self, "Error", f"Training directory not found: {train_dir}")
            return
        if not os.path.exists(vali_dir):
            QMessageBox.critical(self, "Error", f"Validation directory not found: {vali_dir}")
            return

        num_classes = len([
            name for name in os.listdir(train_dir)
            if os.path.isdir(os.path.join(train_dir, name))
        ])
        if num_classes == 0:
            QMessageBox.critical(self, "Error", "No classes found in training directory!")
            return

        model = build_mobilenetv2(num_classes, (params["width"], params["height"], 3))
        model.compile(
            optimizer=Adam(learning_rate=params["learning_rate"]),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            # rotation_range=20,
            # width_shift_range=0.2,
            # height_shift_range=0.2,
            # horizontal_flip=True
        )

        train_gen = datagen.flow_from_directory(
            train_dir,
            target_size=(params["width"], params["height"]),
            batch_size=params["batch_size"],
            class_mode='categorical'
        )

        val_gen = datagen.flow_from_directory(
            vali_dir,
            target_size=(params["width"], params["height"]),
            batch_size=params["batch_size"],
            class_mode='categorical'
        )

        plotter = LiveTrainingPlotter(loss_series, error_series, loss_view, error_view)
        callback = TrainingPlotCallback(plotter)

        history = model.fit(
            train_gen,
            epochs=params["epochs"],
            validation_data=val_gen,
            callbacks=[callback]
        )

        save_training_results(params["name"], history, model, params["split"])
        training_list.addItem(params["name"])

        for i in range(len(history.history['loss'])):
            print(
                f"Epoch {i + 1}: "
                f"Loss = {history.history['loss'][i]:.4f}, "
                f"Accuracy = {history.history['accuracy'][i]:.4f}, "
                f"Val Loss = {history.history['val_loss'][i]:.4f}, "
                f"Val Accuracy = {history.history['val_accuracy'][i]:.4f}"
            )

        QMessageBox.information(self, "Success", "Training completed successfully!")
        start_btn.setText("Run")
        start_btn.setEnabled(True)
        self.navigate_callback("inference")

    except Exception as e:
        QMessageBox.critical(self, "Error", f"Training failed:\n{str(e)}")


def build_mobilenetv2(num_classes, input_shape):
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=base_model.input, outputs=predictions)


def save_training_results(training_name, history, model, split_name=None):
    training_dir = os.path.join("training", training_name)

    os.makedirs(training_dir, exist_ok=True)

    model.save(os.path.join(training_dir, "model.h5"))

    with open(os.path.join(training_dir, "history.json"), 'w') as f:
        json.dump(history.history, f)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'])
    plt.title('Training Loss')
    plt.subplot(1, 2, 2)
    plt.plot(history.history['val_loss'])
    plt.title('Validation Error')
    plt.savefig(os.path.join(training_dir, "training_plots.png"))
    plt.close()

    # Copy label_map.json
    if split_name:
        source_label_map = os.path.join("split", split_name, "label_map.json")
        target_label_map = os.path.join(training_dir, "label_map.json")

        if os.path.exists(source_label_map):
            shutil.copy(source_label_map, target_label_map)
        else:
            print(f"⚠️ Warning: label_map.json not found in {source_label_map}")

    # Copy split folder
    if split_name:
        source_eval_dir = os.path.join("split", split_name, "evaluation")
        target_eval_dir = os.path.join(training_dir, "evaluation")
        os.makedirs(target_eval_dir, exist_ok=True)

        if os.path.exists(source_eval_dir):
            for subfolder in os.listdir(source_eval_dir):
                subfolder_path = os.path.join(source_eval_dir, subfolder)
                if os.path.isdir(subfolder_path):
                    for filename in os.listdir(subfolder_path):
                        file_path = os.path.join(subfolder_path, filename)
                        if os.path.isfile(file_path):
                            target_path = os.path.join(target_eval_dir, filename)
                            # Optional: rename if duplicates
                            if os.path.exists(target_path):
                                name, ext = os.path.splitext(filename)
                                i = 1
                                while os.path.exists(target_path):
                                    target_path = os.path.join(target_eval_dir, f"{name}_{i}{ext}")
                                    i += 1
                            shutil.copy(file_path, target_path)
        else:
            print(f"⚠️ No evaluation folder in: {source_eval_dir}")


class TrainingPage(QWidget):
    def __init__(self, navigate_callback, parent=None):
        super().__init__(parent)
        self.navigate_callback = navigate_callback
        self.training_name = None
        self.right_splitter = None
        self.start_btn = None
        self.setStyleSheet("background-color: #1e1e1e; color: white;")
        self.init_ui()

    def init_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)

        self.right_splitter = QSplitter(Qt.Vertical)

        # === Config Panel ===
        config_panel = QWidget()
        config_layout = QVBoxLayout(config_panel)

        # --- Training Name ---
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Training Name:"))
        self.training_name = QLineEdit("Training_" + str(len(get_available_trainings()) + 1).zfill(3))
        self.training_name.setStyleSheet("background-color: #252526; color: white;")
        name_row.addWidget(self.training_name)
        config_layout.addLayout(name_row)

        # --- Parameters ---
        grid = QHBoxLayout()
        left_config = QVBoxLayout()
        right_config = QVBoxLayout()

        # --- Split Dropdown ---
        split_row = QHBoxLayout()
        split_row.addWidget(QLabel("Split:"))
        self.split_combo = QComboBox()
        self.split_combo.addItems(get_available_splits())
        self.split_combo.setStyleSheet("background-color: #252526; color: white;")
        split_row.addWidget(self.split_combo)
        left_config.addLayout(split_row)

        # --- Model Dropdown ---
        model_row = QHBoxLayout()
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["MobileNetV2"])
        self.model_combo.setEnabled(False)
        self.model_combo.setStyleSheet("background-color: #252526; color: white;")
        model_row.addWidget(self.model_combo)
        left_config.addLayout(model_row)

        # --- Width & Height ---
        resolution_row = QHBoxLayout()
        resolution_row.addWidget(QLabel("Width:"))
        self.width_input = QSpinBox()
        self.width_input.setRange(32, 512)
        self.width_input.setValue(224)
        resolution_row.addWidget(self.width_input)

        resolution_row.addWidget(QLabel("Height:"))
        self.height_input = QSpinBox()
        self.height_input.setRange(32, 512)
        self.height_input.setValue(224)
        resolution_row.addWidget(self.height_input)
        left_config.addLayout(resolution_row)

        # --- Epoch ---
        epoch_row = QHBoxLayout()
        epoch_row.addWidget(QLabel("Epoch:"))
        self.epoch_input = QSpinBox()
        self.epoch_input.setRange(1, 500)
        self.epoch_input.setValue(10)
        epoch_row.addWidget(self.epoch_input)
        right_config.addLayout(epoch_row)

        # --- Batch Size ---
        batch_row = QHBoxLayout()
        batch_row.addWidget(QLabel("Batch Size:"))
        self.batch_input = QSpinBox()
        self.batch_input.setRange(1, 128)
        self.batch_input.setValue(32)
        batch_row.addWidget(self.batch_input)
        right_config.addLayout(batch_row)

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
        grid.addSpacing(20)
        grid.addLayout(right_config)
        config_layout.addLayout(grid)

        # --- Start Button ---
        self.start_btn = QPushButton("Start Training")
        self.start_btn.setFixedHeight(36)
        self.start_btn.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                padding: 8px;
                border: none;
            }
            QPushButton:hover {
                background-color: #0062a3;
            }
        """)
        start_layout = QHBoxLayout()
        start_layout.addStretch()
        start_layout.addWidget(self.start_btn)
        start_layout.addStretch()
        config_layout.addLayout(start_layout)

        self.right_splitter.addWidget(config_panel)

        # === Charts Area ===
        self.training_list = create_training_list()
        _, self.loss_series, self.error_series, self.loss_chart_view, self.val_chart_view = create_charts()

        chart_holder = QWidget()
        chart_layout = QHBoxLayout(chart_holder)
        chart_layout.addWidget(self.loss_chart_view)
        chart_layout.addWidget(self.val_chart_view)
        self.right_splitter.addWidget(chart_holder)
        self.right_splitter.setSizes([300, 400])

        main_layout.addWidget(self.right_splitter)

        # Connect training start
        self.start_btn.clicked.connect(self.start_training)
        self.refresh_split_list()

    def start_training(self):
        on_start_training(
            self.training_name,
            self.split_combo,
            self.width_input,
            self.height_input,
            self.epoch_input,
            self.batch_input,
            self.lr_input,
            self.training_list,
            self.loss_series,
            self.error_series,
            self.loss_chart_view,
            self.val_chart_view,
            self.start_btn, self
        )

    def refresh_split_list(self):
        self.split_combo.clear()
        splits = get_available_splits()
        self.split_combo.addItems(splits)
        if splits:
            self.split_combo.setCurrentIndex(0)  # select the newest split

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_split_list()
