import json
import os
import re

import cv2
import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal, QPointF
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QWidget, QLabel, QVBoxLayout, QPushButton, QFileDialog, QMessageBox, QHBoxLayout, QGraphicsView, QGraphicsScene,
    QGraphicsPixmapItem, QLineEdit, QTableWidget, QTableWidgetItem, QHeaderView)
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

# Keep session folder
SESSION_OUTPUT_DIR = None

_dataset_page_instance = None


def get_current_session_folder():
    return SESSION_OUTPUT_DIR


def get_or_update_latest_crop_template(new_w=None, new_h=None):
    global recipe_path
    recipe_root = "recipe"
    latest_folder = None
    max_number = -1

    for folder in os.listdir(recipe_root):
        match = re.match(r"Recipe_(\d+)", folder)
        if match:
            num = int(match.group(1))
            if num > max_number:
                max_number = num
                latest_folder = folder

    if not latest_folder:
        return None, None, None

    latest_path = os.path.join(recipe_root, latest_folder)
    recipe_path = os.path.join(latest_path, "recipe.json")
    crop_path = os.path.join(latest_path, "crop.bmp")

    data = {}
    if os.path.exists(recipe_path):
        with open(recipe_path, "r") as f:
            data = json.load(f)

    old_w = int(data.get("w", -1))
    old_h = int(data.get("h", -1))

    # Update JSON if new_w/h is provided and different
    if new_w is not None and new_h is not None:
        if new_w != old_w or new_h != old_h:
            data["w"] = new_w
            data["h"] = new_h
            with open(recipe_path, "w") as f:
                json.dump(data, f, indent=4)
            print(f"[INFO] recipe.json updated: width={new_w}, height={new_h}")

    return crop_path, data.get("w", 0), data.get("h", 0)


def create_new_output_folder():
    base_output = "localization_cropped"
    os.makedirs(base_output, exist_ok=True)

    # Find next available "cropped_image_XX" folder
    i = 1
    while True:
        candidate = os.path.join(base_output, f"cropped_image_{i:02d}")
        if not os.path.exists(candidate):
            os.makedirs(candidate)
            return candidate
        i += 1


def handle_crop(folder_label, roi_map):
    global SESSION_OUTPUT_DIR

    if SESSION_OUTPUT_DIR is None:
        SESSION_OUTPUT_DIR = create_new_output_folder()

    output_dir = SESSION_OUTPUT_DIR
    label_counters = {}

    for file_path, rois in roi_map.items():
        img = cv2.imread(file_path)

        if img is None:
            continue

        filename = os.path.basename(file_path)
        label = filename[0].upper()  # ➜ First letter as label (e.g., A)

        label_folder = os.path.join(output_dir, label)
        os.makedirs(label_folder, exist_ok=True)

        # Initialize label counter
        if label not in label_counters:
            existing_files = os.listdir(label_folder)
            existing_indices = [
                int(match.group(1)) for f in existing_files
                if (match := re.match(rf"{label}_(\d+)\.bmp", f))
            ]
            label_counters[label] = max(existing_indices, default=0) + 1

        # Crop and save
        for roi in rois:
            if len(roi) < 4:
                continue  # skip invalid
            x, y, w, h = roi[:4]
            cropped_img = img[y:y + h, x:x + w]
            count = label_counters[label]
            save_name = f"{label}_{count:03d}.bmp"
            save_path = os.path.join(label_folder, save_name)
            cv2.imwrite(save_path, cropped_img)
            label_counters[label] += 1

    folder_label.setText(f"Saved to: {SESSION_OUTPUT_DIR}")
    QMessageBox.information(None, "Done", "Cropped images saved successfully.")


def match_all_templates(thumbnail_widget, roi_map, template_img, threshold: float, iou_thresh: float, min_score: float,
                        width: int, height: int, aspect_min: float, aspect_max: float):
    # IOU = Compute Intersection over Union
    folder = thumbnail_widget.getPath()
    if not folder:
        QMessageBox.warning(None, "No Folder", "Please select a folder first.")
        return

    roi_map.clear()

    for filename in os.listdir(folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            full_path = os.path.join(folder, filename)

            img = cv2.imread(full_path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            pad = 100

            # # Add border to grayscale image
            # padded_gray = cv2.copyMakeBorder(
            #     gray, pad, pad, pad, pad,
            #     borderType=cv2.BORDER_REPLICATE
            # )

            # Apply template matching on padded image
            res = cv2.matchTemplate(gray, template_img, cv2.TM_CCOEFF_NORMED)

            # Find locations of matches
            locations = np.where(res >= threshold)
            scores = res[locations]

            # Adjust coordinates back (since padding shifts everything)
            boxes = [(x, y, width, height, scores[i])
                     for i, (y, x) in enumerate(zip(*locations))]

            # Sort by score (high to low)
            boxes.sort(key=lambda b: b[4], reverse=True)

            # Apply manual NMS
            kept = []
            for x, y, w, h, score in boxes:
                if w < width or h < height:
                    continue
                aspect_ratio = w / h
                if aspect_ratio < aspect_min or aspect_ratio > aspect_max:
                    continue

                box = np.array([x, y, x + w, y + h])
                keep = True
                for prev in kept:
                    iou = compute_iou(box, np.array(prev[:4]))
                    if iou > iou_thresh:
                        keep = False
                        break
                if keep:
                    kept.append((box[0], box[1], box[2], box[3], score))

            # Convert final boxes to ROI format (x, y, w, h, score)
            rois = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1), round(score, 3)) for (x1, y1, x2, y2, score) in kept]

            # Filter by min_score
            filtered_rois = [r for r in rois if r[4] >= min_score]

            if filtered_rois:
                roi_map[full_path] = filtered_rois

            print(f"kept1 : {kept}")

            params = {
                "threshold": threshold,
                "iou_thresh": iou_thresh,
                "min_score": min_score,
                "width": width,
                "height": height,
                "aspect_min": aspect_min,
                "aspect_max": aspect_max,
                "pad": pad
            }

            with open(recipe_path, "w") as f:
                json.dump(params, f, indent=4)

    QMessageBox.information(None, "ROI Complete", "Template matching and ROI filtering done.")


def compute_iou(box1, box2):
    """box = [x1, y1, x2, y2]"""
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return interArea / float(box1Area + box2Area - interArea)


def draw_rois_on_pixmap(pixmap: QPixmap, rois: list, highlight_index: int = -1) -> QPixmap:
    if pixmap.isNull() or not rois:
        return pixmap

    qimg = pixmap.toImage().convertToFormat(QImage.Format_RGB32)
    width, height = qimg.width(), qimg.height()
    ptr = qimg.bits()
    ptr.setsize(qimg.byteCount())
    img_rgba = np.array(ptr).reshape((height, width, 4)).copy()

    img = cv2.cvtColor(img_rgba, cv2.COLOR_BGRA2BGR)

    for i, roi in enumerate(rois):
        x, y, w, h = roi[:4]
        # score = roi[4] if len(roi) >= 5 else None  # Check if score exists

        color = (255, 0, 0) if i == highlight_index else (0, 0, 255)
        thickness = 3

        # Draw rectangle
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    qimg_with_boxes = QImage(img_rgb.data, img_rgb.shape[1], img_rgb.shape[0],
                             img_rgb.strides[0], QImage.Format_RGB888)

    return QPixmap.fromImage(qimg_with_boxes)


class ImageViewer(QGraphicsView):
    roiClicked = pyqtSignal(QPointF)  # Emit point when user clicks

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.pixmapItem = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmapItem)
        self.setScene(self.scene)
        self.setMouseTracking(True)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            pos = self.mapToScene(event.pos())
            self.roiClicked.emit(pos)  # Emit click position
        super().mousePressEvent(event)

    def updateImage(self, pixmap: QPixmap):
        self.pixmapItem.setPixmap(pixmap)
        self.fitInView(self.pixmapItem, Qt.KeepAspectRatio)


class ThumbnailWidget(QWidget, FileSystemEventHandler):
    refreshSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        FileSystemEventHandler.__init__(self)
        self.path = None
        self.filename = []
        self.multiplier = 0
        self.updateImage = None
        self.observer = Observer()

        layout = QHBoxLayout(self)
        self.buttons = []

        for i in range(7):
            button = QPushButton()
            if i == 0:
                button.setText("Previous")
                button.clicked.connect(lambda: self.changeMultiplier(False))
            elif i == 6:
                button.setText("Next")
                button.clicked.connect(lambda: self.changeMultiplier(True))
            else:
                button.clicked.connect(self.buttonAction)
            button.setFixedSize(90, 60)
            layout.addWidget(button)
            self.buttons.append(button)

        self.setLayout(layout)
        self.refreshSignal.connect(self.refresh)

    def setDelegates(self, updateImageFunc):
        self.updateImage = updateImageFunc

    def updatePath(self, path):
        if path != self.path:
            self.path = path

            if self.observer.is_alive():
                self.observer.stop()
                self.observer.join()

            self.observer = Observer()
            self.observer.schedule(self, path=self.path, recursive=False)
            self.observer.start()

            self.refresh()

    def refresh(self):
        self.filename.clear()

        # If no valid path, clear all button text and exit
        if not self.path or not os.path.isdir(self.path):
            for i in range(1, 6):
                self.buttons[i].setText("")
            return

        for file in os.listdir(self.path):
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.filename.append(file)
        self.filename.sort(key=lambda f: os.path.getmtime(os.path.join(self.path, f)))

        for i in range(1, 6):
            idx = (self.multiplier * 5) + (i - 1)
            if idx < len(self.filename):
                self.buttons[i].setText(self.filename[idx])
            else:
                self.buttons[i].setText("")

    def buttonAction(self):
        btn = self.sender()
        if btn.text():
            full_path = os.path.join(self.path, btn.text())
            pixmap = QPixmap(full_path)

            # Update current image path
            self.parent().viewer.current_image_path = full_path

            # Check if this image has stored ROI
            rois = self.parent().roi_map.get(full_path)
            if rois:
                pixmap = draw_rois_on_pixmap(pixmap, rois)

            if self.updateImage:
                self.updateImage(pixmap)
                self.parent().update_roi_table_for_current_image()

    def changeMultiplier(self, increase):
        max_pages = (len(self.filename) - 1) // 5
        if increase and self.multiplier < max_pages:
            self.multiplier += 1
            self.refresh()
        elif not increase and self.multiplier > 0:
            self.multiplier -= 1
            self.refresh()

    def getPath(self):
        return self.path


class GenerateDataset(QWidget):
    def __init__(self):
        super().__init__()
        self.width_input = QLineEdit()
        self.height_input = QLineEdit()
        self.threshold_input = QLineEdit("0.4")  # default match threshold
        self.iou_thresh_input = QLineEdit("0.5")  # default IOU threshold for NMS
        self.min_score_input = QLineEdit("0.4")  # default min score
        self.aspect_min_input = QLineEdit("0.2")  # default aspect ration min
        self.aspect_max_input = QLineEdit("5.0")  # default aspect ration max
        self.viewer = ImageViewer()
        self.thumbnail = ThumbnailWidget()
        self.folder_label = QLabel("")

        self.template_size_loaded = False
        self.template_img = None  # Initialize at the start

        self.roi_map = {}  # key = image_path, value = list of (x, y, w, h)

        self.viewer.roiClicked.connect(self.on_image_clicked)

        self.setup_ui()

    def setup_ui(self):
        main_layout = QHBoxLayout()

        # === Left Panel ===
        select_folder = QPushButton('Select Folder')
        select_folder.clicked.connect(self.openFileDialog)

        match_button = QPushButton("Match Template")
        match_button.clicked.connect(self.match_all_images_and_update_current)

        crop_button = QPushButton('Crop and Save')
        crop_button.clicked.connect(self.on_crop_and_save)

        # Button row layout
        button_row = QHBoxLayout()
        button_row.addWidget(select_folder)
        button_row.addWidget(match_button)
        button_row.addWidget(crop_button)

        self.thumbnail.setDelegates(self.viewer.updateImage)

        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignTop)
        left_panel.addLayout(button_row)
        left_panel.addWidget(self.viewer, stretch=8)
        left_panel.addWidget(self.thumbnail, stretch=1)

        # === Right Panel ===
        right_panel = QVBoxLayout()
        right_panel.setAlignment(Qt.AlignTop)

        title = QLabel("Localization Page")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("font-size: 16px; color: white; padding: 10px;")
        right_panel.addWidget(title)

        self.folder_label.setStyleSheet("color: lightgray; font-size: 12px; padding-top: 5px;")
        right_panel.addWidget(self.folder_label)

        # Table
        # Parameter Table
        param_table = QTableWidget(7, 2)
        param_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        param_table.verticalHeader().setVisible(False)
        param_table.horizontalHeader().setStretchLastSection(True)
        param_table.setEditTriggers(QTableWidget.NoEditTriggers)
        param_table.setStyleSheet("QHeaderView::section { color: black; }")

        param_table.resizeRowsToContents()

        param_table.setItem(0, 0, QTableWidgetItem("Threshold"))
        param_table.setCellWidget(0, 1, self.threshold_input)

        param_table.setItem(1, 0, QTableWidgetItem("IOU Threshold"))
        param_table.setCellWidget(1, 1, self.iou_thresh_input)

        param_table.setItem(2, 0, QTableWidgetItem("Min Score"))
        param_table.setCellWidget(2, 1, self.min_score_input)
        param_table.setItem(3, 0, QTableWidgetItem("Aspect Ratio Min"))
        param_table.setCellWidget(3, 1, self.aspect_min_input)

        param_table.setItem(4, 0, QTableWidgetItem("Aspect Ratio Max"))
        param_table.setCellWidget(4, 1, self.aspect_max_input)

        param_table.setItem(5, 0, QTableWidgetItem("Width"))
        param_table.setCellWidget(5, 1, self.width_input)

        param_table.setItem(6, 0, QTableWidgetItem("Height"))
        param_table.setCellWidget(6, 1, self.height_input)

        # ROI Table
        roi_table = QTableWidget()
        roi_table.setColumnCount(6)
        header = roi_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        roi_table.setHorizontalHeaderLabels(["No.", "X", "Y", "Width", "Height", "Score"])

        roi_table.verticalHeader().setVisible(False)
        roi_table.setEditTriggers(QTableWidget.NoEditTriggers)
        roi_table.setSelectionBehavior(QTableWidget.SelectRows)
        roi_table.setStyleSheet("QHeaderView::section { color: black; }")

        self.roi_table = roi_table

        self.roi_table.cellClicked.connect(self.on_roi_row_selected)

        right_panel.addWidget(param_table)

        right_panel.addWidget(QLabel("Current Image ROIs:"))
        right_panel.addWidget(self.roi_table)

        right_panel.addStretch()
        right_panel.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        # Combine both panels
        main_layout.addLayout(left_panel, stretch=5)
        main_layout.addLayout(right_panel, stretch=3)

        self.setLayout(main_layout)

    def openFileDialog(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select a folder")
        if folder_path:
            self.thumbnail.updatePath(folder_path)

    def original_width_height(self):
        if self.template_size_loaded:
            return self.template_height, self.template_width, self.template_img  # Return cached

        template_path, w, h = get_or_update_latest_crop_template()
        print("template image : " + template_path)
        if template_path:
            template_img = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            if template_img is not None:
                th, tw = template_img.shape
                self.template_width = tw
                self.template_height = th
                self.template_img = template_img  # Store it for reuse
                self.width_input.setText(str(tw))
                self.height_input.setText(str(th))
                self.template_size_loaded = True
                print(f"[INFO] Loaded original template size: width={tw}, height={th}")
                return th, tw, template_img

        # return None, None, None

    def match_all_images_and_update_current(self):
        th, tw, template_img = self.original_width_height()
        if template_img is None:
            QMessageBox.warning(self, "Error", "Failed to load template image.")
            return

        try:
            threshold = float(self.threshold_input.text())
            iou_thresh = float(self.iou_thresh_input.text())
            min_score = float(self.min_score_input.text())
            width = int(self.width_input.text())
            height = int(self.height_input.text())
            aspect_min = float(self.aspect_min_input.text())
            aspect_max = float(self.aspect_max_input.text())
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter valid numeric values.")
            return

        # self.match_threshold = threshold
        match_all_templates(
            self.thumbnail, self.roi_map, template_img, threshold, iou_thresh, min_score, width, height, aspect_min,
            aspect_max)

        current_path = getattr(self.viewer, "current_image_path", None)
        if current_path:
            pixmap = QPixmap(current_path)
            rois = self.roi_map.get(current_path)

            if rois:
                pixmap = draw_rois_on_pixmap(pixmap, rois)
            self.viewer.updateImage(pixmap)

        self.update_roi_table_for_current_image()

    def on_crop_and_save(self):
        if not self.roi_map:
            QMessageBox.warning(self, "No ROIs", "No ROIs available. Please run matching first.")
            return
        handle_crop(self.folder_label, self.roi_map)

    def update_roi_table_for_current_image(self):
        # ROI Table
        current_path = self.viewer.current_image_path if hasattr(self.viewer, "current_image_path") else None
        if not current_path:
            return

        rois = self.roi_map.get(current_path, [])
        self.roi_table.setRowCount(0)
        for i, (x, y, w, h, score) in enumerate(rois):
            self.roi_table.insertRow(i)
            items = [
                QTableWidgetItem(str(i + 1)),
                QTableWidgetItem(str(x)),
                QTableWidgetItem(str(y)),
                QTableWidgetItem(str(w)),
                QTableWidgetItem(str(h)),
                QTableWidgetItem(str(score))
            ]
            for col, item in enumerate(items):
                item.setTextAlignment(Qt.AlignCenter)
                self.roi_table.setItem(i, col, item)

    def on_roi_row_selected(self, row):
        current_path = getattr(self.viewer, "current_image_path", None)
        if not current_path:
            return

        rois = self.roi_map.get(current_path, [])
        pixmap = QPixmap(current_path)
        if not pixmap.isNull():
            highlighted_pixmap = draw_rois_on_pixmap(pixmap, rois, highlight_index=row)
            self.viewer.updateImage(highlighted_pixmap)

    def on_image_clicked(self, point):
        current_path = getattr(self.viewer, "current_image_path", None)
        if not current_path:
            return

        rois = self.roi_map.get(current_path, [])
        for i, (x, y, w, h, _) in enumerate(rois):
            if x <= point.x() <= x + w and y <= point.y() <= y + h:
                self.roi_table.selectRow(i)
                self.on_roi_row_selected(i)
                break

    def reset_state(self):
        self.roi_map.clear()
        self.viewer.updateImage(QPixmap())  # Clear image
        self.template_img = None
        self.template_size_loaded = False
        self.template_width = 0
        self.template_height = 0
        self.viewer.current_image_path = None
        self.roi_table.setRowCount(0)

        # Clear input fields (but keep thresholds if you want)
        self.width_input.clear()
        self.height_input.clear()

        self.thumbnail.path = None
        self.thumbnail.filename.clear()
        self.thumbnail.multiplier = 0
        self.thumbnail.refresh()
        self.folder_label.setText("")
