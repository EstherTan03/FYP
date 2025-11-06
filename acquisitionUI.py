import os
import gc
from contextlib import contextmanager
from typing import Any, Generator, cast
from datetime import datetime

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QVBoxLayout,
    QLabel,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QMainWindow,
    QHBoxLayout,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsLineItem,
    QTableWidget, QHeaderView, QTableWidgetItem, QFileDialog, QMenu, QSizePolicy
)
from PyQt6.QtGui import QPixmap, QImage, QColor, QPen, QAction
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QPointF, QLineF, QRectF, QPoint
import numpy as np
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time
import GXCamera

class AcquisitionPage(QMainWindow):

    def __init__(self):
        super().__init__()

        # Labels
        self.cameraName = QLabel("Camera:")
        self.cameraName.setFixedHeight(20)      # Fix height to prevent this widget use up all space
        self.cameraStatus = QLabel("Status:")
        self.cameraStatus.setFixedHeight(20)    # Fix height to prevent this widget use up all space
        self.labelX = QLabel("X: 0")
        self.labelY = QLabel("Y: 0")
        self.labelR = QLabel("R: 0")
        self.labelG = QLabel("G: 0")
        self.labelB = QLabel("B: 0")

        # Buttons
        self.button0 = QPushButton('Single Acquisition', clicked=self.singleAcquisition)
        self.button1 = QPushButton('Auto Exposure', clicked=self.autoExposure)
        button2 = QPushButton('Draw Rectangle', clicked=self.drawRectangle)
        self.button3 = QPushButton('Start Acquisition', clicked=self.continuousAcquisition)
        self.button3.setCheckable(True)
        button4 = QPushButton('Select Folder', clicked=self.openFileDialog)

        # Table
        self.table1 = MyTable(4)
        self.table2 = MyTable(2)

        # Image Viewer
        self.viewer = ImageViewer()

        # Thumbnail
        self.thumbnail = ThumbnailWidget()

        # Setup Delegates
        self.viewer.setDelegates(self.updateLabel, self.table1.setContent, self.thumbnail.getPath)
        self.thumbnail.setDelegates(self.viewer.updateImage)

        # Create Toolbox Layout
        toolbox = QHBoxLayout()
        toolbox.setAlignment(Qt.AlignmentFlag.AlignLeft)
        toolbox.addWidget(button4)
        toolbox.addWidget(button2)
        toolbox.addWidget(self.labelX)
        toolbox.addWidget(self.labelY)
        toolbox.addWidget(self.labelR)
        toolbox.addWidget(self.labelG)
        toolbox.addWidget(self.labelB)

        # Create Left Panel Layout
        left_panel = QVBoxLayout()
        left_panel.setAlignment(Qt.AlignmentFlag.AlignTop)
        left_panel.addLayout(toolbox, stretch=1)
        left_panel.addWidget(self.viewer, stretch=8)
        left_panel.addWidget(self.thumbnail, stretch=1)

        # Create Right Panel Layout
        right_panel = QVBoxLayout()
        right_panel.setAlignment(Qt.AlignmentFlag.AlignTop)
        right_panel.addWidget(self.cameraName)
        right_panel.addWidget(self.cameraStatus)
        right_panel.addWidget(self.table1)
        right_panel.addWidget(self.table2)
        right_panel.addWidget(self.button0)
        right_panel.addWidget(self.button3)
        right_panel.addWidget(self.button1)

        # Create Main Layout
        main_layout = QHBoxLayout()
        main_layout.addLayout(left_panel, stretch=5)
        main_layout.addLayout(right_panel, stretch=2)

        # Create central widget
        widget = QWidget(self)
        self.setCentralWidget(widget)
        widget.setLayout(main_layout)


        self.myCamera = GXCamera.MyCamera(self.cameraEvent) # Provide a callback
        self.myCamera.connectDevice()
        # self.myCamera.receivedSignal.connect(self.cameraParser)

    def drawRectangle(self):
        if self.viewer.drawingStep == 0:
            self.viewer.drawingStep = 1

    def openFileDialog(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select a folder")
        if folder_path:
            self.thumbnail.updatePath(folder_path)
            # print(folder_path)

    def continuousAcquisition(self):
        if self.button3.isChecked():  # Start
            self.myCamera.captureContinuously()
        else:  # Stop
            self.myCamera.stopCapture()

    def singleAcquisition(self):
        self.myCamera.captureOnce()

    def cameraEvent(self, arg: GXCamera.Payload):
        event = arg.event
        features = arg.features
        if event == GXCamera.Event.update_image:
            image = features[GXCamera.Feature.CameraImage]
            self.viewer.updateImage(image)
        elif event == GXCamera.Event.update_camera_status:
            cam_status = features[GXCamera.Feature.CameraStatus]
            cam_id = features[GXCamera.Feature.CameraID]
            self.cameraStatus.setText(f"Status: {cam_status}")
            self.cameraName.setText(f"Camera: {cam_id}")
        elif event == GXCamera.Event.update_exposure_par:
            exposure_par = {}
            for key, value in features.items():
                exposure_par[key.name] = value
            self.table2.setContent(exposure_par)

    def autoExposure(self):
        if self.viewer.selectedROI is not None:
            item = self.table2.getContent(get_input=False)
            if GXCamera.Feature.ExpectedGrayValue.name in item:
                g = item[GXCamera.Feature.ExpectedGrayValue.name]
                x, y, w, h = self.viewer.selectedROI.getOffset(x_div=8, y_div=2, w_div=16, h_div=2)
                self.myCamera.autoExpose(x, y, w, h, int(g))
        pass

    def updateLabel(self, scenePos, color):
        x = int(scenePos.x())
        y = int(scenePos.y())
        self.labelX.setText(f"X: {x}")
        self.labelY.setText(f"Y: {y}")
        self.labelR.setText(f"R: {color.red()}")
        self.labelG.setText(f"G: {color.green()}")
        self.labelB.setText(f"B: {color.blue()}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Enter:
            if self.viewer.selectedROI is not None:
                content = self.table1.getContent()
                self.viewer.selectedROI.setCoordinate(content)
                self.table1.setContent(self.viewer.selectedROI.getCoordinate())
            if items := self.table2.getContent():
                # Got some logical problem here
                self.table2.setContent(items)

class MyTable(QTableWidget):
    def __init__(self, row):
        super().__init__(row, 3)
        self.setHorizontalHeaderLabels(["Parameters", "Current Value", "New Value"])
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(20)
        # Make columns stretch to fit the table width
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        # Make table height fit to total_height
        total_height = self.horizontalHeader().height()
        for row in range(self.rowCount()):
            total_height += self.rowHeight(row)
        total_height += 2 * self.frameWidth()
        self.setFixedHeight(total_height)
        # Make column 1 & 2 read-only
        for row in range(self.rowCount()):
            for col in range(0,2):
                item = QTableWidgetItem()
                item.setFlags(item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                self.setItem(row, col, item)

    # Got some logical problem here
    def setContent(self, dictionary: dict, dm=2):
        if bool(dictionary):  # Set new text to table
            # print(dictionary)
            for row, (key, value) in enumerate(dictionary.items()):
                if row in range(self.rowCount()):
                    item0 = self.item(row, 0)
                    item1 = self.item(row, 1)
                    if isinstance(key, str):
                        item0.setText(f"{key}")
                    if isinstance(value, float):
                        valueText = f"{value:.{dm}f}"
                        item1.setText(f"{valueText}")
                    else:
                        item1.setText(f"{value}")
                    self.setItem(row, 0, item0)
                    self.setItem(row, 1, item1)
                else:
                    print("Table out of range.")
                    break
        else:
            for row in range(self.rowCount()):
                for col in range(self.columnCount()):
                    if (item := self.item(row, col)) is not None:
                        # print(f"row: {row}, col: {col}")
                        item.setText("")
                        self.setItem(row, col, item)

    def getContent(self, get_input=True):
        dictionary = {}
        if get_input:
            col = 2
        else:
            col = 1
        for row in range(self.rowCount()):
            if (item0 := self.item(row, 0)) is not None \
            and (item2 := self.item(row, col)) is not None:
                if item2.text() != "":
                    dictionary[item0.text()] = item2.text()
                    item2.setText("")
                    self.setItem(row, col, item2)
        return dictionary

class ThumbnailWidget(QWidget, FileSystemEventHandler):
    refreshSignal = pyqtSignal()

    def __init__(self):
        super().__init__()
        FileSystemEventHandler.__init__(self)
        # Delegates
        self.updateImage = None
        self.observer = Observer()
        self.multiplier = 0

        self.path = None
        self.filename = []
        layout = QHBoxLayout(self)

        for i in range(7):
            button = QPushButton()

            if i == 0:  # First button
                button.clicked.connect(lambda: self.changeMultiplier(increment=False))
                button.setText("Previous")
            elif i == 6: # Last button
                button.clicked.connect(lambda: self.changeMultiplier(increment=True))
                button.setText("Next")
            else:
                button.clicked.connect(lambda: self.buttonAction())
                button.setText("")

            # Need to calculate the width and height
            button.setFixedWidth(90)
            button.setFixedHeight(60)
            layout.addWidget(button)

        self.setLayout(layout)
        self.refreshSignal.connect(self.refresh)

    def setDelegates(self, updateImage):
        self.updateImage = updateImage

    def updatePath(self, path):
        if path != self.path:   # Change of path
            self.path = path

            # Restart observer
            if self.observer.is_alive():
                self.observer.stop()
                self.observer.join()    # This is equivalent to thread.join(), a blocking call
                del self.observer
                gc.collect()
                self.observer = Observer()
                # print("Observer has restarted.")

            self.observer.schedule(self, path=self.path, recursive=False)
            self.observer.start()

            while not self.observer.is_alive(): # Wait observer to run
                time.sleep(0.1)
            # print("Observer has started.")

            self.refresh()

    def refresh(self):
        # Update all the filenames
        self.filename.clear()
        for item in os.listdir(self.path):
            if item.endswith((".png", ".jpg", ".jpeg", ".bmp")):
                self.filename.append(item)
        self.filename.sort(key=lambda f: os.path.getmtime(self.path + "/" + f))

        # Update button 1 to 5
        layout = self.layout()
        for i in range(1, layout.count() - 1):
            button = cast(QPushButton, layout.itemAt(i).widget())
            count = layout.count() - 2
            filename_index = count*self.multiplier + i - 1
            if len(self.filename) > filename_index:
                button.setText(self.filename[filename_index])
            else:
                button.setText("")

    def buttonAction(self):
        clicked_button = cast(QPushButton, self.sender())
        if clicked_button.text() != "":
            image = QImage(self.path + "/" + clicked_button.text())
            self.updateImage(image)

    def changeMultiplier(self, increment):
        if increment:
            # Whether it is meaningful to increment
            layout = self.layout()
            count = layout.count() - 2
            ratio = (len(self.filename) / count) - 1
            if ratio > self.multiplier:
                self.multiplier += 1
                self.refresh()
        else:
            if self.multiplier >= 1:
                self.multiplier -= 1
                self.refresh()

    def on_created(self, event):
        # print(f"Created: {event.src_path}")
        self.refreshSignal.emit()

    def on_deleted(self, event):
        # print(f"Deleted: {event.src_path}")
        self.refreshSignal.emit()

    def getPath(self):
        return self.path

class ImageViewer(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.drawingStep = 0

        # These 2 items are referencing self.scene
        self.selectedROI = None
        self.pixmapItem = QGraphicsPixmapItem(self.createImageFromArray())
        self.isUpdating = False

        # These are delegates
        self.updateLabel = None
        self.updateTable = None
        self.getPath = None

        self.scene = QGraphicsScene(self)
        # Avoid 0xC0000409 Error, BSP tree corruption error, especially dynamically remove/add item
        self.scene.setItemIndexMethod(QGraphicsScene.ItemIndexMethod.NoIndex)
        self.scene.addItem(self.pixmapItem)

        self.setScene(self.scene)
        self.setMouseTracking(True)  # Enable mouse tracking

        self.show()

    def setDelegates(self, updateLabel, updateTable, getPath):
        self.updateLabel = updateLabel
        self.updateTable = updateTable
        self.getPath = getPath

    def wheelEvent(self, event):
        try:
            factor = 1.25 if event.angleDelta().y() > 0 else 0.8
            self.scale(factor, factor)
            scale_x = self.transform().m11()  # Horizontal scale
            scale_y = self.transform().m22()  # Vertical scale
        except Exception as e:
            print(e)
        #print(f"Scale factors - X: {scale_x}, Y: {scale_y}")

    def mouseMoveEvent(self, event):
        if (pixel_info := self.getScenePos(event.pos())) is not None:
            scenePos, color = pixel_info
            self.updateLabel(scenePos, color)
            if self.drawingStep == 2 and self.selectedROI is not None:
                self.selectedROI.setRect(scenePos)
                self.updateTable(self.selectedROI.getCoordinate())

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.leftClickEvent(event)
        elif event.button() == Qt.MouseButton.RightButton:
            self.rightClickEvent(event)

    def rightClickEvent(self, event):
        def saveImage():
            if (path := self.getPath()) is not None:
                now = datetime.now()
                formatted = path + "/" + now.strftime("%Y_%m_%d_%H_%M_%S") + ".bmp"

                pixmap = self.pixmapItem.pixmap()
                if pixmap.save(formatted, "BMP"):
                    print(f"{formatted} saved.")
                else:
                    print(f"{formatted} save failed.")

        menu = QMenu(self)

        action_save_image = QAction("Save Image", self)
        action_save_image.triggered.connect(lambda: saveImage())

        menu.addAction(action_save_image)
        menu.exec(event.globalPosition().toPoint())  # Blocking call

    def leftClickEvent(self, event):
        if (pixel_info := self.getScenePos(event.pos())) is not None:
            scenePos, color = pixel_info
            if self.drawingStep == 0:   # Selection event
                with self.getPointerROI(scenePos) as ROI:
                    if ROI is None: # Pointed on empty space
                        print("pointed on empty space")
                        self.removeSelection()
                        self.updateTable({})
                    elif ROI is self.selectedROI:   # Pointed on same ROI
                        print("pointed on same ROI")
                    elif ROI is not None and ROI is not self.selectedROI:   # Pointed on different ROI
                        print("Pointed on different ROI")
                        self.removeSelection()
                        self.selectedROI = ROI
                        self.selectedROI.setColor(r=0, g=0, b=255)
                        self.updateTable(self.selectedROI.getCoordinate())
                    del ROI
                    gc.collect()
            elif self.drawingStep == 1: # Drawing first point
                self.removeSelection()
                self.selectedROI = RectangleROI(scenePos)
                self.scene.addItem(self.selectedROI)
                self.updateTable(self.selectedROI.getCoordinate())
                self.drawingStep = 2
            elif self.drawingStep == 2: self.drawingStep = 0    # Terminate the drawing process

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete and self.drawingStep == 0:
            if self.selectedROI is not None:
                self.scene.removeItem(self.selectedROI) # Need to be careful here
                del self.selectedROI    # Remove referencing
                gc.collect()
                self.selectedROI = None
                self.updateTable({})

    def updateImage(self, image: QImage, fps=50):
        # target_time = 1/fps
        # print(f"Target time: {target_time}")
        #
        # if not self.isUpdating:
        #     self.isUpdating = True
        #     start_time = time.time()
        pixmap = QPixmap.fromImage(image)  # this conversion only can be done on UI thread
        self.pixmapItem.setPixmap(pixmap)  # Update the pixmap
        #     stop_time = time.time()
        #     elapsed_time = stop_time - start_time
        #     print(f"elapsed time: {elapsed_time}")
        #     if elapsed_time < target_time:
        #         diff = target_time - elapsed_time
        #         print(f"diff: {diff}")
        #         time.sleep(diff)
        #     self.isUpdating = False
        # else:
        #     print("Dump frame")

        # print(f"Elapsed time: {elapsed_time} seconds.")

    def removeSelection(self):
        if self.selectedROI is not None:  # Remove old reference
            self.selectedROI.setColor(r=255, g=0, b=0)
            # print("Remove selected ROI")
            del self.selectedROI
            gc.collect()
            self.selectedROI = None

    def getScenePos(self, coordinate: QPoint):
        scenePos = self.mapToScene(coordinate)  # Convert view coordinates to scene coordinates
        if self.pixmapItem is not None:
            if self.pixmapItem.contains(scenePos):  # Ensure the point is within the image
                pixmap = self.pixmapItem.pixmap()
                image = pixmap.toImage()
                pixel_value = image.pixel(scenePos.toPoint())
                color = QColor(pixel_value)
                # print(f"r: {color.red()}, g: {color.green()}, b: {color.blue()}")

                return scenePos, color
            else:
                return None
        else:
            return None

    @contextmanager
    def getPointerROI(self, scene_pos: QPointF) -> Generator['RectangleROI', Any, None]:
        items = self.scene.items(scene_pos)
        # print(items)
        selectedItem = None
        try:
            for item in items:
                if isinstance(item, RectangleROI):
                    selectedItem = item
                    break
            yield selectedItem
        finally:
            del items
            del selectedItem
            gc.collect()

    @contextmanager
    def getImage(self) -> Generator['QGraphicsPixmapItem', Any, None]:
        items = self.scene.items()
        # print(items)
        selectedItem = None
        try:
            for item in items:
                if isinstance(item, QGraphicsPixmapItem):
                    selectedItem = item
                    break
            yield selectedItem
        finally:
            del items
            del selectedItem
            gc.collect()

    @staticmethod
    def createImageFromArray():
        # Create a sample NumPy image (RGB)
        height, width = 200, 300
        numpy_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
        # Convert NumPy array to QImage
        qImageColor = QImage(numpy_image.data, width, height, width * 3, QImage.Format.Format_RGB888)

        # Create a sample NumPy image (Mono)
        numpy_image = np.random.randint(0, 255, (height, width), dtype=np.uint8)
        # Convert NumPy array to QImage
        qImageMono = QImage(numpy_image.data, width, height, width, QImage.Format.Format_Grayscale8)

        # Convert QImage to QPixmap
        return QPixmap.fromImage(qImageColor)

class RectangleROI(QGraphicsItem):
    def __init__(self, scenePos):
        super().__init__()

        self.coordinate0 = [int(scenePos.x()), int(scenePos.y())]
        self.rectItem = QGraphicsRectItem(self.coordinate0[0], self.coordinate0[1], 3, 3, self)

        line1, line2 = self.calculateLine(self.rectItem.rect())
        self.line1 = QGraphicsLineItem(line1, self)
        self.line2 = QGraphicsLineItem(line2, self)

        self.setColor(r=0, g=0, b=255)

    def getOffset(self, x_div=1, y_div=1, w_div=1, h_div=1):
        rect = self.rectItem.rect()

        offsetX = rect.center().x() - rect.width()/2
        offsetY = rect.center().y() - rect.height()/2

        offsetX = round(offsetX / int(x_div)) * int(x_div)
        offsetY = round(offsetY / int(y_div)) * int(y_div)
        width = round(rect.width() / int(w_div)) * int(w_div)
        height = round(rect.height() / int(h_div)) * int(h_div)

        return offsetX, offsetY, width, height

    def getCoordinate(self):
        rect = self.rectItem.rect()
        return {"x": rect.center().x(),
                "y": rect.center().y(),
                "w": rect.width(),
                "h": rect.height()}

    def setCoordinate(self, dictionary):
        # Need to check out of bound
        # print(dictionary)
        if bool(dictionary):
            rect = self.rectItem.rect()
            for key, value in dictionary.items():
                if key == "x":
                    center = QPointF(float(value), rect.center().y())
                    rect.moveCenter(center)
                elif key == "y":
                    center = QPointF(rect.center().x(), float(value))
                    rect.moveCenter(center)
                elif key == "w":
                    center = rect.center()
                    rect.setWidth(float(value))
                    rect.moveCenter(center)
                elif key == "h":
                    center = rect.center()
                    rect.setHeight(float(value))
                    rect.moveCenter(center)
            self.updateOverlay(rect)

    def setRect(self, scenePos):
        coordinate1 = [int(scenePos.x()), int(scenePos.y())]
        x,y,w,h = self.rectify(self.coordinate0, coordinate1)

        rect = QRectF(x, y, w, h)
        self.updateOverlay(rect)

    def updateOverlay(self, rect):
        line1,line2 = self.calculateLine(rect)
        self.rectItem.setRect(rect)
        self.line1.setLine(line1)
        self.line2.setLine(line2)

    def contains(self, scenePos):
        # margin = 3
        # zone = 0
        point = QPointF(scenePos.x(), scenePos.y())
        if self.rectItem.contains(point):
            # if self.line1.contains(point) or self.line2.contains(point):
            #     print("center")
            return True
        else:
            return False

    def setColor(self, r=0, g=0, b=0):
        self.rectItem.setBrush(QColor(r,g,b,50))
        pen = QPen(QColor(r,g,b))
        pen.setWidthF(0.5)
        self.rectItem.setPen(pen)
        self.line1.setPen(pen)
        self.line2.setPen(pen)

    @staticmethod
    def calculateLine(rect):
        p1 = rect.center() + QPointF(-3,0)
        p2 = rect.center() + QPointF(3,0)
        line1 = QLineF(p1,p2)

        p3 = rect.center() + QPointF(0,-3)
        p4 = rect.center() + QPointF(0,3)
        line2 = QLineF(p3,p4)

        return line1, line2

    @staticmethod
    def rectify(coordinate0, coordinate1):

        w = coordinate1[0] - coordinate0[0]
        h = coordinate1[1] - coordinate0[1]

        if w >= 0:
            if h >= 0:
                startX = coordinate0[0]
                startY = coordinate0[1]
                if w < 3: width = 3
                else: width = w + 1
                if h < 3: height = 3
                else: height = h + 1
                return startX, startY, width, height
            else:
                h = abs(h)
                if w < 3: width = 3
                else: width = w + 1
                if h < 3: height = 3
                else: height = h + 1
                startX = coordinate0[0]
                startY = coordinate0[1] - height + 1
                return startX, startY, width, height
        else:
            if h >= 0:
                w = abs(w)
                if w < 3: width = 3
                else: width = w + 1
                if h < 3: height = 3
                else: height = h + 1
                startX = coordinate0[0] - width + 1
                startY = coordinate0[1]
                return startX, startY, width, height
            else:
                h = abs(h)
                w = abs(w)
                if w < 3: width = 3
                else: width = w + 1
                if h < 3: height = 3
                else: height = h + 1
                startX = coordinate0[0] - width + 1
                startY = coordinate0[1] - height + 1
                return startX, startY, width, height

    # NotImplementedError: QGraphicsItem.boundingRect() is abstract and must be overridden
    # NotImplementedError: QGraphicsItem.paint() is abstract and must be overridden
    def boundingRect(self):
        return self.rectItem.boundingRect()

    def paint(self, painter, option, widget=None):
        pass
