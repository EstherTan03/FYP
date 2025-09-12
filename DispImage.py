import sys
import os
import gc
from contextlib import contextmanager
from typing import Any, Generator, cast
from datetime import datetime

from PyQt5.QtWidgets import (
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
    QTableWidget, QHeaderView, QTableWidgetItem, QFileDialog, QMenu, QSizePolicy, QAction
)
from PyQt5.QtGui import QPixmap, QImage, QColor, QPen
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QPointF, QLineF, QRectF, QPoint
import numpy as np
# import gxipy as gx
import threading
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time


class MainWindow(QMainWindow):
    connectedSignal = pyqtSignal(tuple)

    def __init__(self):
        super().__init__()
        # self.device_manager = gx.DeviceManager()
        self.cam = None

        self.setWindowTitle("Display Image with PyQt")
        self.setGeometry(100, 100, 1000, 600)

        # Labels
        self.cameraName = QLabel("Camera:")
        self.cameraName.setFixedHeight(20)  # Fix height to prevent this widget use up all space
        self.cameraStatus = QLabel("Status:")
        self.cameraStatus.setFixedHeight(20)  # Fix height to prevent this widget use up all space
        self.labelX = QLabel("X: 0")
        self.labelY = QLabel("Y: 0")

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

        # show the window
        self.show()

        self.updater = ImageUpdater()
        self.updater.updateImageSignal.connect(self.viewer.updateImage)
        self.updater.doneSignal.connect(self.stopAcquisition)
        self.connectedSignal.connect(self.updateStatus)

        # thread = threading.Thread(target=self.autoConnectCamera, daemon=True)
        # thread.start()

    def drawRectangle(self):
        if self.viewer.drawingStep == 0:
            self.viewer.drawingStep = 1

    def openFileDialog(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select a folder")
        if folder_path:
            self.thumbnail.updatePath(folder_path)

    def continuousAcquisition(self):
        #if self.cam is not None:   # Checking this is not thread safe, instance deleted in another thread
        text = self.cameraStatus.text()
        status = text.replace("Status: ", "")
        if status == "Connected":
            if self.button3.isChecked():  # Start
                self.cam.stream_on()
                dataStream = self.cam.data_stream[0]
                self.updater.run(dataStream)
                self.button3.setText('Stop Acquisition')
                self.button0.setEnabled(False)
                self.button1.setEnabled(False)
            else:  # Stop
                self.updater.stop()
                self.button3.setText('Start Acquisition')
        else:
            return

    def singleAcquisition(self):
        text = self.cameraStatus.text()
        status = text.replace("Status: ", "")
        if status == "Connected":
            def returnOne():
                return 1

            self.cam.stream_on()
            dataStream = self.cam.data_stream[0]
            self.updater.runUntil(dataStream, function=returnOne, condition=1)
            self.button3.setEnabled(False)
            self.button1.setEnabled(False)
        else:
            return

    def stopAcquisition(self, status):
        if not status:
            # stop data acquisition
            self.cam.stream_off()
            self.button3.setEnabled(True)
            self.button0.setEnabled(True)
            self.button1.setEnabled(True)
            # Read from camera
            remote_device_feature = self.cam.get_remote_device_feature_control()
            result = self.readCameraFeature(remote_device_feature, ["ExpectedGrayValue", "ExposureTime"])
            self.table2.setContent({"Gray Value": result[0], "Exposure Time": result[1]})
            print("Stream off")

    def autoExposure(self):
        text = self.cameraStatus.text()
        status = text.replace("Status: ", "")
        if status == "Connected" and self.viewer.selectedROI is not None:
            self.button3.setEnabled(False)
            self.button0.setEnabled(False)

            # ROI = Items[self.viewer.selectedROI] # Use method getSceneItem(index) instead
            x, y, w, h = self.viewer.selectedROI.getOffset(x_div=8, y_div=2, w_div=16, h_div=2)

            remote_device_feature = self.cam.get_remote_device_feature_control()

            content = self.table2.getContent()
            if (value := content.get("Gray Value")) is not None:
                expectedGrayValue = int(value)
            else:
                result = self.readCameraFeature(remote_device_feature, ["ExpectedGrayValue"])
                expectedGrayValue = int(result[0])

            try:
                # Reset OffsetX, OffsetY
                self.writeCameraFeature(remote_device_feature, ["AAROIOffsetX", "AAROIOffsetY"], [0, 0])
                # Set Parameters
                self.writeCameraFeature(remote_device_feature, ["AAROIWidth", "AAROIHeight", "ExpectedGrayValue"],
                                        [w, h, expectedGrayValue])
                self.writeCameraFeature(remote_device_feature, ["AAROIOffsetX", "AAROIOffsetY"], [x, y])
                self.writeCameraFeature(remote_device_feature, ["ExposureAuto"], ["Once"])
            except ValueError as e:
                print(e)
            else:
                def autoExposureDone():
                    result = self.readCameraFeature(remote_device_feature, ["ExposureAuto"])
                    return result[0]

                self.cam.stream_on()
                dataStream = self.cam.data_stream[0]
                self.updater.runUntil(dataStream, function=autoExposureDone, condition="Off")

    @staticmethod
    def readCameraFeature(remote_device_feature, string_list):
        result_list = []
        gxFeature = GxFeatureDict()

        for string in string_list:
            if remote_device_feature.is_implemented(string):
                if remote_device_feature.is_readable(string):
                    try:
                        if gxFeature.getType(string) == "int":
                            result_list.append(remote_device_feature.get_int_feature(string).get())
                        elif gxFeature.getType(string) == "enum":
                            # Enum type return in a tuple, discard the first element
                            result_str, result = remote_device_feature.get_enum_feature(string).get()
                            result_list.append(result)
                        elif gxFeature.getType(string) == "float":
                            result_list.append(remote_device_feature.get_float_feature(string).get())
                        else:
                            raise ValueError(f"{gxFeature.getType(string)} is invalid.")
                    except Exception as e:
                        raise ValueError(f"{e}")
                else:
                    raise ValueError(f"{string} is not readable.")
            else:
                raise ValueError(f"{string} is not implemented.")
        return result_list

    @staticmethod
    def writeCameraFeature(remote_device_feature, string_list, input_list):
        gxFeature = GxFeatureDict()

        for index in range(len(string_list)):
            string = string_list[index]
            input = input_list[index]
            if remote_device_feature.is_implemented(string):
                if remote_device_feature.is_writable(string):
                    try:
                        if gxFeature.getType(string) == "int":
                            remote_device_feature.get_int_feature(string).set(int(input))
                        elif gxFeature.getType(string) == "enum":
                            remote_device_feature.get_enum_feature(string).set(input)
                        else:
                            raise ValueError(f"{gxFeature.getType(string)} is invalid.")
                    except Exception as e:
                        raise ValueError(f"{e}")
                else:
                    raise ValueError(f"{string} is not writable.")
            else:
                raise ValueError(f"{string} is not implemented.")

    # def autoConnectCamera(self):
    #     status = ""
    #     while True:
    #         dev_num, dev_info_list = self.device_manager.update_all_device_list()
    #         # dev_info_list is a list of dictionary.
    #         # print(f"Info list {dev_info_list}")
    #         if dev_num == 0:
    #             # Reinitialize self.device_manager and self.cam
    #             del self.cam  # Because this thread is deleting this instance, checking the status is UI thread will cause problem
    #             del self.device_manager
    #             gc.collect()
    #             # self.device_manager = gx.DeviceManager()
    #             self.cam = None
    #             if status != "Disconnected":
    #                 status = "Disconnected"
    #                 self.connectedSignal.emit(("No Device", status))
    #         else:
    #             if self.cam is None:
    #                 try:
    #                     self.cam = self.device_manager.open_device_by_index(1)
    #                     # Load user set 0?
    #                     if status != "Connected":
    #                         status = "Connected"
    #                         self.connectedSignal.emit((dev_info_list[0]['device_id'], status))
    #                 #except gx.Exception.InvalidAccess:
    #                     #if status != "Disconnected":
    #                         #status = "Disconnected"
    #                         #self.connectedSignal.emit((dev_info_list[0]['device_id'], status))
    #                 finally:
    #                     if status != "Disconnected":
    #                         status = "Disconnected"
    #                         self.connectedSignal.emit((dev_info_list[0]['device_id'], status))
    #         time.sleep(1)

    def updateStatus(self, status):
        self.cameraName.setText(f"Camera: {status[0]}")
        self.cameraStatus.setText(f"Status: {status[1]}")
        if status[1] == "Connected":
            # Read from camera
            remote_device_feature = self.cam.get_remote_device_feature_control()
            result = self.readCameraFeature(remote_device_feature, ["ExpectedGrayValue", "ExposureTime"])
            self.table2.setContent({"Gray Value": result[0], "Exposure Time": result[1]})
        else:
            self.table2.setContent({})

    def updateLabel(self, scenePos):
        x = int(scenePos.x())
        y = int(scenePos.y())
        self.labelX.setText(f"X: {x}")
        self.labelY.setText(f"Y: {y}")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Enter:
            if self.viewer.selectedROI is not None:
                content = self.table1.getContent()
                # print(content)
                self.viewer.selectedROI.setCoordinate(content)
                self.table1.setContent(self.viewer.selectedROI.getCoordinate())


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
            for col in range(0, 2):
                item = QTableWidgetItem()
                item.setFlags(item.flags() ^ Qt.ItemFlag.ItemIsEditable)
                self.setItem(row, col, item)

    def setContent(self, dictionary, dm=2):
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

    def getContent(self):
        dictionary = {}
        for row in range(self.rowCount()):
            if (item0 := self.item(row, 0)) is not None \
                    and (item2 := self.item(row, 2)) is not None:
                if item2.text() != "":
                    dictionary[item0.text()] = item2.text()
                    item2.setText("")
                    self.setItem(row, 2, item2)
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
            elif i == 6:  # Last button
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
        if path != self.path:  # Change of path
            self.path = path

            # Restart observer
            if self.observer.is_alive():
                self.observer.stop()
                self.observer.join()  # This is equivalent to thread.join(), a blocking call
                del self.observer
                gc.collect()
                self.observer = Observer()
                # print("Observer has restarted.")

            self.observer.schedule(self, path=self.path, recursive=False)
            self.observer.start()

            while not self.observer.is_alive():  # Wait observer to run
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
            filename_index = count * self.multiplier + i - 1
            if len(self.filename) > filename_index:
                button.setText(self.filename[filename_index])
            else:
                button.setText("")

    def buttonAction(self):
        clicked_button = cast(QPushButton, self.sender())
        if clicked_button.text() != "":
            qPixmap = QPixmap(self.path + "/" + clicked_button.text())
            self.updateImage(qPixmap)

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


class ImageUpdater(QObject):
    updateImageSignal = pyqtSignal(QPixmap)
    doneSignal = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.dataStream = None
        self.function = None
        self.condition = None

        self.running = False
        self.thread = threading.Thread(target=self.updateImageContinuously, daemon=True)
        self.thread.start()

    def updateImageContinuously(self):
        while True:
            if self.running:
                raw_image = self.dataStream.get_image()
                pixmap = self.convertRawToQPixmap(raw_image)
                self.updateImageSignal.emit(pixmap)

                if self.function is not None and self.condition is not None:
                    if self.function() == self.condition:
                        self.running = False
                        self.doneSignal.emit(self.running)
            else:
                time.sleep(0.1)  # Idling

    def run(self, dataStream):
        def returnOne():
            return 1

        self.dataStream = dataStream
        self.function = returnOne
        self.condition = 0
        self.running = True

    def runUntil(self, dataStream, function=None, condition=None):
        if function is not None and condition is not None:
            self.dataStream = dataStream
            self.function = function
            self.condition = condition
            self.running = True

    def stop(self):
        # self.running = False  # Got error, thread abruptly stopped
        self.condition = 1

    @staticmethod
    def convertRawToQPixmap(raw_image):
        numpy_image = raw_image.get_numpy_array()
        # h,w,c = numpy_image.shape   # Only 2 outputs are returned instead of 3 for Mono image
        h, w = numpy_image.shape
        qImage = QImage(numpy_image.data, w, h, w, QImage.Format.Format_Grayscale8)
        return QPixmap(qImage)


class ImageViewer(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.drawingStep = 0

        # These 2 items are referencing self.scene
        self.selectedROI = None
        self.pixmapItem = QGraphicsPixmapItem(self.createImageFromArray())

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

    # All the event is like spaghetti, how to clean up?
    def mouseMoveEvent(self, event):
        if (scenePos := self.getScenePos(event.pos())) is not None:
            self.updateLabel(scenePos)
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
        if (scenePos := self.getScenePos(event.pos())) is not None:
            if self.drawingStep == 0:  # Selection event
                with self.getPointerROI(scenePos) as ROI:
                    if ROI is None:  # Pointed on empty space
                        print("pointed on empty space")
                        self.removeSelection()
                        self.updateTable({})
                    elif ROI is self.selectedROI:  # Pointed on same ROI
                        print("pointed on same ROI")
                    elif ROI is not None and ROI is not self.selectedROI:  # Pointed on different ROI
                        print("Pointed on different ROI")
                        self.removeSelection()
                        self.selectedROI = ROI
                        self.selectedROI.setColor(r=0, g=0, b=255)
                        self.updateTable(self.selectedROI.getCoordinate())
                    del ROI
                    gc.collect()
            elif self.drawingStep == 1:  # Drawing first point
                self.removeSelection()
                self.selectedROI = RectangleROI(scenePos)
                self.scene.addItem(self.selectedROI)
                self.updateTable(self.selectedROI.getCoordinate())
                self.drawingStep = 2
            elif self.drawingStep == 2:
                self.drawingStep = 0  # Terminate the drawing process

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Delete and self.drawingStep == 0:
            if self.selectedROI is not None:
                self.scene.removeItem(self.selectedROI)  # Need to be careful here
                del self.selectedROI  # Remove referencing
                gc.collect()
                self.selectedROI = None
                self.updateTable({})

    def updateImage(self, pixmap: QPixmap):
        self.pixmapItem.setPixmap(pixmap)  # Update the pixmap

    def removeSelection(self):
        if self.selectedROI is not None:  # Remove old reference
            self.selectedROI.setColor(r=255, g=0, b=0)
            # print("Remove selected ROI")
            del self.selectedROI
            gc.collect()
            self.selectedROI = None

    def getScenePos(self, coordinate: QPoint) -> QPointF | None:
        scenePos = self.mapToScene(coordinate)  # Convert view coordinates to scene coordinates
        if self.pixmapItem is not None:
            if self.pixmapItem.contains(scenePos):  # Ensure the point is within the image
                return scenePos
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

        offsetX = rect.center().x() - rect.width() / 2
        offsetY = rect.center().y() - rect.height() / 2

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
        x, y, w, h = self.rectify(self.coordinate0, coordinate1)

        rect = QRectF(x, y, w, h)
        self.updateOverlay(rect)

    def updateOverlay(self, rect):
        line1, line2 = self.calculateLine(rect)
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
        self.rectItem.setBrush(QColor(r, g, b, 50))
        pen = QPen(QColor(r, g, b))
        pen.setWidthF(0.5)
        self.rectItem.setPen(pen)
        self.line1.setPen(pen)
        self.line2.setPen(pen)

    @staticmethod
    def calculateLine(rect):
        p1 = rect.center() + QPointF(-3, 0)
        p2 = rect.center() + QPointF(3, 0)
        line1 = QLineF(p1, p2)

        p3 = rect.center() + QPointF(0, -3)
        p4 = rect.center() + QPointF(0, 3)
        line2 = QLineF(p3, p4)

        return line1, line2

    @staticmethod
    def rectify(coordinate0, coordinate1):

        w = coordinate1[0] - coordinate0[0]
        h = coordinate1[1] - coordinate0[1]

        if w >= 0:
            if h >= 0:
                startX = coordinate0[0]
                startY = coordinate0[1]
                if w < 3:
                    width = 3
                else:
                    width = w + 1
                if h < 3:
                    height = 3
                else:
                    height = h + 1
                return startX, startY, width, height
            else:
                h = abs(h)
                if w < 3:
                    width = 3
                else:
                    width = w + 1
                if h < 3:
                    height = 3
                else:
                    height = h + 1
                startX = coordinate0[0]
                startY = coordinate0[1] - height + 1
                return startX, startY, width, height
        else:
            if h >= 0:
                w = abs(w)
                if w < 3:
                    width = 3
                else:
                    width = w + 1
                if h < 3:
                    height = 3
                else:
                    height = h + 1
                startX = coordinate0[0] - width + 1
                startY = coordinate0[1]
                return startX, startY, width, height
            else:
                h = abs(h)
                w = abs(w)
                if w < 3:
                    width = 3
                else:
                    width = w + 1
                if h < 3:
                    height = 3
                else:
                    height = h + 1
                startX = coordinate0[0] - width + 1
                startY = coordinate0[1] - height + 1
                return startX, startY, width, height

    # NotImplementedError: QGraphicsItem.boundingRect() is abstract and must be overridden
    # NotImplementedError: QGraphicsItem.paint() is abstract and must be overridden
    def boundingRect(self):
        return self.rectItem.boundingRect()

    def paint(self, painter, option, widget=None):
        pass


# Temporary solution
class GxFeatureDict:
    def __init__(self):
        self.featureDict = {"AAROIHeight": "int",
                            "AAROIWidth": "int",
                            "AAROIOffsetX": "int",
                            "AAROIOffsetY": "int",
                            "ExpectedGrayValue": "int",
                            "ExposureAuto": "enum",
                            "ExposureTime": "float"}

    def getType(self, feature):
        return self.featureDict[feature]


if __name__ == '__main__':
    app = QApplication(sys.argv)

    # create the main window and display it
    window = MainWindow()

    # start the event loop
    sys.exit(app.exec())
