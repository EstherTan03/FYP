import json
import os
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PyQt6.QtCore import Qt, pyqtSignal, QPointF
from PyQt6.QtGui import QPixmap, QImage
from PyQt6.QtWidgets import QWidget, QPushButton, QHBoxLayout, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, \
    QTableWidgetItem, QFileDialog, QLabel, QHeaderView, QTableWidget, QVBoxLayout
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

import Classification
from generate_datasetUI import recipe_dir
from trainingUI import myDL


class ObjectDetector:
    def __init__(self):
        self.model = None
        self.label_map = {}
        self.get_latest_model()
    #     self.predictions = []
    #
    # def callback(self, arg: Classification.Payload):
    #     event = arg.event
    #     features = arg.features
    #
    #     if event == Classification.Event.inference_result:
    #         self.show_result(features)
    #
    # def show_result(self, features: dict):
    #
    #     # Extract values
    #     for key, item in features.items():
    #         match key:
    #             case Classification.Feature.pred_class:
    #                 self.pred_class = item
    #             case Classification.Feature.pred_score:
    #                 self.pred_score = item
    #
    #     # Store result
    #     self.predictions.append({
    #         "pred_class": self.pred_class,
    #         "pred_score": self.pred_score
    #     })

    def get_latest_model(self):
        """Load model + label_map.json + recipe.json from the recipe folder."""
        global model_path, label_path, recipe_path, crop_path
        try:
            recipes = recipe_dir()  # fixed recipe directory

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

            self.latest_model(model_path, label_path)

        except Exception as e:
            print(f"[ERROR] get_latest_model failed: {e}")
            return

    def latest_model(self, model_path, label_path):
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

        # print(f"[INFO] Using recipe: {latest_recipe}")
        print(f"[INFO] Label map keys: {list(self.label_map.keys())[:10]}")
        return True

    def detect_and_crop_with_scores(self, image_path):
        # myDL.setCallback(self.callback)

        """Return list of (x, y, w, h, pred_class, pred_score) for THIS image."""
        print(f"imgp: {image_path}")
        print(f"crpp: {crop_path}")

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("[WARN] image not found or unreadable")
            return []

        final_rois = []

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

        # --- Template match (with guards) ---
        template_img = cv2.imread(crop_path, cv2.IMREAD_GRAYSCALE)
        if template_img is None:
            print("[WARN] template not found")
            return []
        th, tw = template_img.shape[:2]
        H, W = img.shape[:2]
        if th > H or tw > W:
            print("[WARN] template bigger than image; skip")
            return []

        res = cv2.matchTemplate(img, template_img, cv2.TM_CCOEFF_NORMED)

        # --- Candidates ---
        ys, xs = np.where(res >= threshold)
        scores = res[ys, xs]
        boxes = [(int(x), int(y), width, height, float(scores[i]))
                 for i, (y, x) in enumerate(zip(ys, xs))]
        boxes.sort(key=lambda b: b[4], reverse=True)

        # --- IoU NMS + aspect checks ---
        kept = []
        for x, y, w, h, sc in boxes:
            if w < width or h < height:
                continue
            ar = w / float(h) if h > 0 else 0.0
            if ar < aspect_min or ar > aspect_max:
                continue

            box = np.array([x, y, x + w, y + h])
            keep = True
            for prev in kept:
                iou = compute_iou(box, np.array(prev[:4]))
                if iou > iou_thresh:
                    keep = False
                    break
            if keep:
                kept.append((box[0], box[1], box[2], box[3], sc))

        # --- Convert + filter ---
        rois = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1), round(sc, 3))
                for (x1, y1, x2, y2, sc) in kept]
        filtered_rois = [r for r in rois if r[4] >= min_score]

        if not filtered_rois:
            print("[DBG] No ROIs after filtering.")
            return final_rois

        # --- Map THIS image to its per-image prediction via loader order ---
        folder = os.path.dirname(image_path)

        try:
            # pred_scores, pred_classes, ordered_files = myDL.inferenceFromFile2(folder)
            pred_scores, pred_classes, ordered_files = myDL.inferenceFromFile2(r"Runtime")
            print(f"[INFO] pred_scores: {pred_scores}")
            print(f"[INFO] pred_classes: {pred_classes}")
            print(f"[INFO] ordered_files: {ordered_files}")
        except ValueError:
            # Fallback if your inferenceFromFile2 doesn’t return files (yet)
            pred_scores, pred_classes = myDL.inferenceFromFile2(folder)
            exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
            ordered_files = [os.path.join(folder, f) for f in os.listdir(folder)
                             if f.lower().endswith(exts)]
            # Lexicographic sort (matches ImageFolder default in single-class folder)
            ordered_files.sort(key=lambda p: os.path.basename(p).lower())

        path_norm = os.path.normpath(image_path)
        files_norm = [os.path.normpath(p) for p in ordered_files]
        try:
            idx = files_norm.index(path_norm)
        except ValueError:
            bname = os.path.basename(path_norm)
            idx = next((i for i, p in enumerate(files_norm) if os.path.basename(p) == bname), -1)

        if 0 <= idx < min(len(pred_scores), len(pred_classes)):
            img_score = float(pred_scores[idx])
            img_class = str(pred_classes[idx])
        else:
            img_score, img_class = 0.0, "Unknown"

        # --- Plain for-loop: attach THIS image's (class, score) to each ROI row ---
        for (x, y, w, h, _local) in filtered_rois:
            # clamp to image bounds to avoid drawing/cropping crashes later
            x = max(0, min(x, W - 1))
            y = max(0, min(y, H - 1))
            w = max(1, min(w, W - x))
            h = max(1, min(h, H - y))
            final_rois.append((x, y, w, h, img_class, img_score))

        print(f"[DBG] candidates={len(boxes)} kept_after_nms={len(kept)} final={len(filtered_rois)}")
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
        self.thumbnail = ThumbnailWidget(self)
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
        self.roi_table = QTableWidget(0, 5)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Predicted Class", "Predicted Score"]
        )
        self.roi_table.setStyleSheet("QHeaderView::section { color: white; }")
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

    def update_table(self, rois):
        print("Updating table with", len(rois), "ROIs")  # Debug
        self.roi_table.clearContents()
        self.roi_table.setRowCount(0)
        self.roi_table.setColumnCount(5)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Predicted Class", "Predicted Score"]
        )

        for i, (x, y, w, h, pred_class, pred_score) in enumerate(rois):
            # 🔹 Safely cast NumPy scalars to Python
            x = int(x)
            y = int(y)


            row_data = [
                i + 1,
                x,
                y,
                pred_class,
                pred_score,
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

    def __init__(self, parent=None):
        super().__init__(parent)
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
