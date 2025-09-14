import os
import shutil

import cv2

import torch
import torch.nn.functional as F

from PyQt6.QtCore import Qt, pyqtSignal, QPointF
from PyQt6.QtGui import QPixmap, QPainter, QPen, QImage
from PyQt6.QtWidgets import QWidget, QPushButton, QHBoxLayout, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, \
    QTableWidgetItem, QFileDialog, QLabel, QHeaderView, QTableWidget, QVBoxLayout

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from functools import partial
import json
import numpy as np

from generate_datasetUI import recipe_dir


class ObjectDetector:
    def __init__(self):
        self.model = None
        self.label_map = {}
        self.get_latest_model()
        self.latest_model()

    def get_latest_model(self):
        """Load model + label_map.json + recipe.json from the recipe folder."""
        global model_path, label_path, recipe_path, crop_path
        try:
            recipes = recipe_dir()  # your fixed recipe directory
            if not os.path.exists(recipes):
                print("[WARN] Recipe folder not found")
                return

            # Define expected files inside the recipe folder
            model_path = "myModelCheckpoint.pth"
            label_path = os.path.join(recipes, "label_map.json")
            recipe_path = os.path.join(recipes, "recipe.json")
            crop_path = os.path.join(recipes, "crop.bmp")

            # Validate
            missing = []
            for f in [model_path, label_path, recipe_path, crop_path]:
                if not os.path.exists(f):
                    missing.append(f)
            if missing:
                print(f"[WARN] Missing files: {missing}")
            else:
                print(f"[INFO] Loaded recipe setup from {recipes}")

        except Exception as e:
            print(f"[ERROR] get_latest_model failed: {e}")

    def latest_model(self):
        # --- Find latest recipe folder ---
        latest_recipe = recipe_dir()

        # --- Paths ---
        label_path = os.path.join(latest_recipe, "label_map.json")

        # --- Load model (PyTorch .pth) ---
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location="cpu")
                if hasattr(self, "model") and self.model is not None:
                    self.model.load_state_dict(checkpoint)
                    self.model.eval()
                    print(f"[INFO] Loaded model weights from: {model_path}")
                else:
                    print("[WARN] self.model is not defined, weights loaded but not assigned")
            except Exception as e:
                print(f"[WARN] Failed to load model '{model_path}': {e}")
                self.model = None
        else:
            print("[WARN] Model checkpoint not found")
            self.model = None

        # --- Load label map from latest recipe ---
        if os.path.exists(label_path):
            try:
                with open(label_path, "r") as f:
                    lm = json.load(f)
                if isinstance(lm, dict) and "class_labels" in lm:
                    labels = lm["class_labels"]
                    self.label_map = {str(i): labels[i] for i in range(len(labels))}
                elif isinstance(lm, dict):
                    self.label_map = {str(k): v for k, v in lm.items()}
                elif isinstance(lm, list):
                    self.label_map = {str(i): lm[i] for i in range(len(lm))}
                else:
                    self.label_map = {}
            except Exception as e:
                print(f"[WARN] Failed to read label_map '{label_path}': {e}")
                self.label_map = {}
        else:
            print("[WARN] label_map.json not found in latest recipe")
            self.label_map = {}

        print(f"[INFO] Using recipe: {latest_recipe}")
        print(f"[INFO] Label map keys: {list(self.label_map.keys())[:10]}")
        return True

    def detect_and_crop_with_scores(self, image_path):
        """Return list of (x,y,w,h, local_score, label, ai_score)."""
        print(f"imgp: {image_path}")
        print(f"crpp: {crop_path}")

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        final_rois = []
        roi_map = {}

        # --- Load recipe params ---
        if os.path.exists(recipe_path):
            with open(recipe_path, "r") as f:
                data = json.load(f)
        else:
            print("[WARN] No recipe.json found")
            return []

        threshold = float(data.get("threshold", -1))
        iou_thresh = float(data.get("iou_thresh", -1))
        min_score = float(data.get("min_score", -1))
        width = int(data.get("width", -1))
        height = int(data.get("height", -1))
        aspect_min = float(data.get("aspect_min", -1))
        aspect_max = float(data.get("aspect_max", -1))
        pad = int(data.get("pad", -1))

        # --- Load crop template ---
        template_img = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)
        res = cv2.matchTemplate(img, template_img, cv2.TM_CCOEFF_NORMED)

        # --- Find candidate matches ---
        locations = np.where(res >= threshold)
        scores = res[locations]
        boxes = [(x, y, width, height, scores[i])
                 for i, (y, x) in enumerate(zip(*locations))]
        boxes.sort(key=lambda b: b[4], reverse=True)

        # --- Apply NMS ---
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

        # --- Convert to ROI format ---
        rois = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1), round(score, 3))
                for (x1, y1, x2, y2, score) in kept]
        filtered_rois = [r for r in rois if r[4] >= min_score]

        if filtered_rois:
            roi_map[image_path] = filtered_rois
        print(f"kept2 : {kept}")

        # --- Classify each ROI ---
        for i, (x1, y1, x2, y2, local_score) in enumerate(kept):
            label = "Unknown"
            ai_score = None

            if self.model is not None:
                try:
                    # Input size
                    target_w, target_h = self.input_size

                    # Crop + resize
                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0:
                        raise ValueError("empty crop")
                    crop_resized = cv2.resize(crop, (target_w, target_h))

                    # Normalize for PyTorch (0-1, add channel dimension)
                    crop_resized = crop_resized.astype("float32") / 255.0
                    crop_resized = np.expand_dims(crop_resized, axis=0)  # (1,H,W)
                    crop_resized = np.expand_dims(crop_resized, axis=0)  # (1,1,H,W) for grayscale

                    # Convert to tensor
                    tensor = torch.from_numpy(crop_resized).to(torch.float32)
                    with torch.no_grad():
                        logits = self.model(tensor)  # forward pass
                        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

                    class_idx = int(np.argmax(probs))
                    ai_score = float(np.max(probs))
                    label = self.label_map.get(str(class_idx), "Unknown")
                    ai_score = round(ai_score, 2)

                    print(f"[DEBUG] ROI {i}: class_idx={class_idx}, label={label}, ai_score={ai_score}, probs={probs}")

                    # ✅ Only allow A or B labels
                    allowed_labels = {"A", "B"}
                    if label not in allowed_labels:
                        continue

                except Exception as e:
                    print(f"[WARN] predict failed for ROI {i}: {e}")
                    ai_score = None
                    label = "Unknown"

            final_rois.append((x1, y1, width, height, local_score, label, ai_score))
            print(f"final : {final_rois}")

        return final_rois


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

    qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB32)
    width, height = qimg.width(), qimg.height()
    bytes_per_line = qimg.bytesPerLine()

    ptr = qimg.bits()
    ptr.setsize(qimg.sizeInBytes())

    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((height, bytes_per_line))
    arr = arr[:, :width * 4].reshape((height, width, 4)).copy()

    img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

    for i, roi in enumerate(rois):
        x, y, w, h = roi[:4]
        if x < 0 or y < 0 or x + w > width or y + h > height:
            print(f"Skipping invalid ROI: {roi}")
            continue
        color = (255, 0, 0) if i == highlight_index else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    qimg_with_boxes = QImage(
        img_rgb.copy().data, img_rgb.shape[1], img_rgb.shape[0],
        img_rgb.strides[0], QImage.Format.Format_RGB888
    ).copy()

    return QPixmap.fromImage(qimg_with_boxes)


class ShowResult(QWidget):
    def __init__(self):
        super().__init__()
        self.detector = ObjectDetector()  # ✅ new instance
        self.viewer = ImageViewer()
        self.thumbnail = ThumbnailWidget()
        self.roi_map = {}
        self.viewer.roiClicked.connect(self.on_image_clicked)
        self.setup_ui()

    def setup_ui(self):
        layout = QHBoxLayout()

        left = QVBoxLayout()
        select_btn = QPushButton("Select Folder")
        select_btn.clicked.connect(self.open_folder)
        left.addWidget(select_btn)
        left.addWidget(self.viewer)
        left.addWidget(self.thumbnail)

        right = QVBoxLayout()
        self.roi_table = QTableWidget(0, 6)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Local Score", "Class", "AI Score"])
        self.roi_table.setStyleSheet("QHeaderView::section { color: black; }")
        header = self.roi_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.roi_table.verticalHeader().setVisible(False)
        self.roi_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.roi_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.roi_table.cellClicked.connect(self.on_table_row_clicked)
        right.addWidget(QLabel("Detected ROIs: "))
        right.addWidget(self.roi_table)

        layout.addLayout(left, 6)
        layout.addLayout(right, 4)
        self.setLayout(layout)
        self.thumbnail.setDelegates(self.update_image_and_table)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            self.thumbnail.updatePath(folder)

    def update_image_and_table(self, pixmap):
        path = getattr(self.viewer, "current_image_path", None)
        if not path:
            return
        rois = self.detector.detect_and_crop_with_scores(path)  # ✅ use the detector
        self.roi_map[path] = rois
        self.viewer.updateImage(draw_rois_on_pixmap(pixmap, rois))
        self.update_table(rois)

    # def update_table(self, rois):
    #     print("Updating table with", len(rois), "ROIs")  # Debug
    #     self.roi_table.clearContents()
    #     self.roi_table.setRowCount(0)
    #     self.roi_table.setColumnCount(6)
    #     self.roi_table.setHorizontalHeaderLabels(
    #         ["No.", "X", "Y", "Local Score", "Class", "AI Score"])
    #
    #     for i, (x, y, w, h, local_score, label, ai_score) in enumerate(rois):
    #         row_data = [i + 1, x, y, f"{local_score:.2f}", label, f"{ai_score:.2f}"]
    #         self.roi_table.insertRow(i)
    #         for j, val in enumerate(row_data):
    #             item = QTableWidgetItem(str(val))
    #             item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    #             self.roi_table.setItem(i, j, item)
    #
    #     self.roi_table.viewport().update()

    def update_table(self, rois):
        print("Updating table with", len(rois), "ROIs")  # Debug
        self.roi_table.clearContents()
        self.roi_table.setRowCount(0)
        self.roi_table.setColumnCount(6)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Local Score", "Class", "AI Score"]
        )

        for i, (x, y, w, h, local_score, label, ai_score) in enumerate(rois):
            # 🔹 Safely cast NumPy scalars to Python
            x = int(x)
            y = int(y)
            local_score = float(local_score)
            ai_score = float(ai_score) if ai_score is not None else None
            label = str(label)

            row_data = [
                i + 1,
                x,
                y,
                f"{local_score:.2f}",
                label,
                f"{ai_score:.2f}" if ai_score is not None else ""
            ]

            self.roi_table.insertRow(i)
            for j, val in enumerate(row_data):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.roi_table.setItem(i, j, item)

        self.roi_table.viewport().update()

    def on_table_row_clicked(self, row):
        path = getattr(self.viewer, "current_image_path", None)
        if not path or path not in self.roi_map:
            return

        pixmap = QPixmap(path)
        highlighted = draw_rois_on_pixmap(pixmap, self.roi_map[path], highlight_index=row)
        self.viewer.updateImage(highlighted)

        # --- also show cropped ROI ---
        img = cv2.imread(path)
        if img is None:
            return

        x, y, w, h, *_rest = self.roi_map[path][row]
        crop = img[y:y + h, x:x + w]

        if crop.size > 0:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            h_, w_, ch = crop_rgb.shape
            qimg = QImage(crop_rgb.data, w_, h_, ch * w_, QImage.Format.Format_RGB888).copy()
            pixmap_crop = QPixmap.fromImage(qimg)
            self.preview_label.setPixmap(pixmap_crop.scaled(
                self.preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            ))

    def on_image_clicked(self, point):
        path = getattr(self.viewer, "current_image_path", None)
        if not path or path not in self.roi_map:
            return
        for i, (x, y, w, h, *_rest) in enumerate(self.roi_map[path]):
            if x <= point.x() <= x + w and y <= point.y() <= y + h:
                self.roi_table.selectRow(i)
                self.on_table_row_clicked(i)
                break


class ImageViewer(QGraphicsView):
    roiClicked = pyqtSignal(QPointF)

    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.pixmapItem = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmapItem)
        self.setScene(self.scene)
        self.setMouseTracking(True)
        self.current_image_path = None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.roiClicked.emit(self.mapToScene(event.pos()))
        super().mousePressEvent(event)

    def updateImage(self, pixmap):
        self.pixmapItem.setPixmap(pixmap)
        self.fitInView(self.pixmapItem, Qt.AspectRatioMode.KeepAspectRatio)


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
        self.layout = QHBoxLayout(self)
        self.buttons = []

        for i in range(7):
            button = QPushButton()
            button.setFixedSize(90, 60)
            self.layout.addWidget(button)
            self.buttons.append(button)
            if i == 0:
                button.setText("Prev")
                # use partial to avoid lambda late-binding problem
                button.clicked.connect(partial(self.changeMultiplier, False))
            elif i == 6:
                button.setText("Next")
                button.clicked.connect(partial(self.changeMultiplier, True))
            else:
                # bind the index into the callback
                button.clicked.connect(partial(self.buttonAction, i))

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
        if not self.path or not os.path.isdir(self.path):
            for i in range(1, 6):
                self.buttons[i].setText("")
            return

        for file in os.listdir(self.path):
            if file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.filename.append(file)
        # sort newest last -> newest first (if you prefer newest first reverse)
        self.filename.sort(key=lambda f: os.path.getmtime(os.path.join(self.path, f)), reverse=False)

        for i in range(1, 6):
            idx = self.multiplier * 5 + (i - 1)
            if idx < len(self.filename):
                self.buttons[i].setText(self.filename[idx])
            else:
                self.buttons[i].setText("")

    def buttonAction(self, button_index):
        # button_index ranges 1..5 positions (we created buttons for 0..6)
        # Compute actual filename index
        idx = self.multiplier * 5 + (button_index - 1)
        if 0 <= idx < len(self.filename):
            filename = self.filename[idx]
            full_path = os.path.join(self.path, filename)
            pixmap = QPixmap(full_path)
            # ensure parent has viewer attribute
            parent = self.parent()
            if parent and hasattr(parent, "viewer"):
                parent.viewer.current_image_path = full_path
            if self.updateImage:
                self.updateImage(pixmap)

    def changeMultiplier(self, increase):
        if not self.filename:
            return
        max_pages = (len(self.filename) - 1) // 5
        if increase and self.multiplier < max_pages:
            self.multiplier += 1
            self.refresh()
        elif not increase and self.multiplier > 0:
            self.multiplier -= 1
            self.refresh()
