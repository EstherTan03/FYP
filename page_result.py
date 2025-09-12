import os
import shutil

import cv2
from PyQt5.QtCore import Qt, pyqtSignal, QPointF
from PyQt5.QtGui import QPixmap, QPainter, QPen, QImage
from PyQt5.QtWidgets import QWidget, QPushButton, QHBoxLayout, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, \
    QTableWidgetItem, QFileDialog, QLabel, QHeaderView, QTableWidget, QVBoxLayout
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from functools import partial
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input  # optional if model used MobileNetV2


class ObjectDetector:
    def __init__(self, base_dir="training"):
        self.model = None
        self.label_map = {}
        self.get_latest_model(base_dir)
        self.latest_model()

    def get_latest_model(self, base_dir=None):
        """Find the newest training folder under `base_dir` and load model + label_map.json + recipe.json."""
        global model_path, label_path, recipe_path, crop_path
        try:
            if not os.path.exists(base_dir):
                return
            folders = [
                os.path.join(base_dir, f)
                for f in os.listdir(base_dir)
                if os.path.isdir(os.path.join(base_dir, f))
            ]
            if not folders:
                return
            latest = max(folders, key=os.path.getctime)

            model_path = os.path.join(latest, "model.h5")
            label_path = os.path.join(latest, "label_map.json")

            recipe = [
                os.path.join("recipe", f)
                for f in os.listdir("recipe")
                if os.path.isdir(os.path.join("recipe", f))
            ]
            if not recipe:
                return
            recipes = max(recipe, key=os.path.getctime)
            source_recipe = os.path.join(recipes, "recipe.json")
            target_recipe = os.path.join(latest, "recipe.json")

            if os.path.exists(source_recipe):
                shutil.copy(source_recipe, target_recipe)

            recipe_path = os.path.join(latest, "recipe.json")
            crop_path = os.path.join(recipes, "crop.bmp")

        except Exception as e:
            print(f"[ERROR] load_latest_model failed: {e}")

    def latest_model(self):
        if os.path.exists(model_path):
            try:
                self.model = load_model(model_path)
                # Try to infer input size from model if possible
                try:
                    shape = self.model.input_shape  # e.g. (None, 224, 224, 3)
                    if shape and len(shape) >= 3:
                        h, w = shape[1], shape[2]
                        if isinstance(h, int) and isinstance(w, int):
                            self.input_size = (w, h)
                except Exception:
                    pass
            except Exception as e:
                print(f"[WARN] Failed to load model '{model_path}': {e}")
                self.model = None

            if os.path.exists(label_path):
                try:
                    with open(label_path, "r") as f:
                        lm = json.load(f)
                    # label_map might be a dict like {"0":"A","1":"B"} or {"class_labels":["A","B"]}
                    if isinstance(lm, dict) and "class_labels" in lm:
                        # canonicalize to mapping "index str" -> label
                        labels = lm["class_labels"]
                        self.label_map = {str(i): labels[i] for i in range(len(labels))}
                    elif isinstance(lm, dict):
                        # if values look like labels already, try to use directly
                        # But if keys are integers, convert them to str
                        self.label_map = {str(k): v for k, v in lm.items()}
                    elif isinstance(lm, list):
                        # just a list of names
                        self.label_map = {str(i): lm[i] for i in range(len(lm))}
                    else:
                        self.label_map = {}
                except Exception as e:
                    print(f"[WARN] Failed to read label_map '{label_path}': {e}")
                    self.label_map = {}
            print(f"[INFO] Loaded model from: {os.path.dirname(model_path) if os.path.exists(model_path) else 'none'}")
            print(f"[INFO] Label map keys: {list(self.label_map.keys())[:10]}")

    def detect_and_crop_with_scores(self, image_path):
        """Return list of (x,y,w,h, local_score, label, ai_score)."""
        print(f"imgp: {image_path}")
        print(f"crpp: {crop_path}")

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        final_rois = []
        roi_map = {}
        if os.path.exists(recipe_path):
            with open(recipe_path, "r") as f:
                data = json.load(f)

        threshold = float(data.get("threshold", -1))
        iou_thresh = float(data.get("iou_thresh", -1))
        min_score = float(data.get("min_score", -1))
        width = int(data.get("width", -1))
        height = int(data.get("height", -1))
        aspect_min = float(data.get("aspect_min", -1))
        aspect_max = float(data.get("aspect_max", -1))
        pad = int(data.get("pad", -1))

        # # Apply template matching on padded image
        template_img = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)

        res = cv2.matchTemplate(img, template_img, cv2.TM_CCOEFF_NORMED)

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
            roi_map[image_path] = filtered_rois
        print(f"kept2 : {kept}")

        for i, (x1, y1, x2, y2, local_score) in enumerate(kept):
            label = "Unknown"
            ai_score = None

            if self.model is not None:
                try:
                    # Get target size from model if possible, else use fallback
                    if hasattr(self.model, "input_shape") and self.model.input_shape:
                        shape = self.model.input_shape  # (None, H, W, C)
                        target_h = int(shape[1])  # height
                        target_w = int(shape[2])  # width
                    else:
                        target_w, target_h = self.input_size

                    # Crop & resize (cv2.resize expects dsize=(width, height))
                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0:
                        raise ValueError("empty crop")
                    crop_resized = cv2.resize(crop, (target_w, target_h))

                    # IMPORTANT: convert BGR -> RGB if model was trained on RGB (most Keras models)
                    crop_resized = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

                    arr = crop_resized.astype("float32")

                    # use MobileNetV2 preprocessing if available, otherwise normalize
                    try:
                        arr = preprocess_input(arr)  # works for MobileNetV2
                    except Exception:
                        arr = arr / 255.0

                    arr = np.expand_dims(arr, axis=0)

                    preds = self.model.predict(arr, verbose=0)
                    probs = np.asarray(preds)[0]
                    class_idx = int(np.argmax(probs))
                    ai_score = float(np.max(probs))
                    label = self.label_map.get(str(class_idx), self.label_map.get(class_idx, "Unknown"))
                    ai_score = round(ai_score, 2)

                    # DEBUG: print prediction info
                    print(f"[DEBUG] ROI {i}: class_idx={class_idx}, label={label}, ai_score={ai_score}, probs={probs}")

                    # ✅ Keep only A or B from label_map.json
                    allowed_labels = {v for v in self.label_map.values() if v in ("A", "B")}
                    if allowed_labels and label not in allowed_labels:
                        continue  # Skip ROIs outside A/B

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


# def draw_rois_on_pixmap(pixmap, rois, highlight_index=None):
#     annotated = QPixmap(pixmap)
#     painter = QPainter(annotated)
#     pen = QPen(Qt.red, 3)
#     painter.setPen(pen)
#
#     for i, roi in enumerate(rois):
#         x, y, w, h = roi[:4]
#         print(f"x: {x}, y: {y}, w: {w}, h :{h}")
#         if highlight_index is not None and i == highlight_index:
#             pen.setColor(Qt.green)
#         else:
#             pen.setColor(Qt.red)
#         painter.setPen(pen)
#         painter.drawRect(x, y, w, h)
#     painter.end()
#     return annotated
#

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
        header.setSectionResizeMode(QHeaderView.Stretch)
        self.roi_table.verticalHeader().setVisible(False)
        self.roi_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.roi_table.setSelectionBehavior(QTableWidget.SelectRows)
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

    def update_table(self, rois):
        print("Updating table with", len(rois), "ROIs")  # Debug
        self.roi_table.clearContents()
        self.roi_table.setRowCount(0)
        self.roi_table.setColumnCount(6)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Local Score", "Class", "AI Score"])

        for i, (x, y, w, h, local_score, label, ai_score) in enumerate(rois):
            row_data = [i + 1, x, y, f"{local_score:.2f}", label, f"{ai_score:.2f}"]
            self.roi_table.insertRow(i)
            for j, val in enumerate(row_data):
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                self.roi_table.setItem(i, j, item)

        self.roi_table.viewport().update()

    def on_table_row_clicked(self, row):
        path = getattr(self.viewer, "current_image_path", None)
        if not path or path not in self.roi_map:
            return
        pixmap = QPixmap(path)
        highlighted = draw_rois_on_pixmap(pixmap, self.roi_map[path], highlight_index=row)
        self.viewer.updateImage(highlighted)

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
        if event.button() == Qt.LeftButton:
            self.roiClicked.emit(self.mapToScene(event.pos()))
        super().mousePressEvent(event)

    def updateImage(self, pixmap):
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
