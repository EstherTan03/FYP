import json
import os
import sys

from PyQt6.QtCore import pyqtSignal, QPointF, Qt
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QTableWidget, QHeaderView, QLabel, \
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QComboBox, QApplication, QMainWindow

from ServerTest import MyServer


class serverMain(QWidget):
    def __init__(self):
        super().__init__()
        self.viewer = ImageViewer()
        self.roi_map = {}
        self.server = None

        # server
        if self.server is None:
            self.server = MyServer('192.168.10.46', 1234)

        print("Server started.")

        layout = QHBoxLayout()

        # --- Left Side ---
        left = QVBoxLayout()
        # Label
        left.addWidget(QLabel("Select Recipe:"))

        # Dropdown
        self.recipe_dropdown = QComboBox()
        left.addWidget(self.recipe_dropdown)

        # Load all recipe folders into dropdown
        self.load_recipes()

        # Connect selection change
        self.recipe_dropdown.currentIndexChanged.connect(self.on_recipe_selected)

        # Image Viewer
        left.addWidget(self.viewer)

        # --- Buttons below ImageViewer ---
        button_layout = QHBoxLayout()
        start_btn = QPushButton("Start")
        setup_btn = QPushButton("Setup")

        start_btn.clicked.connect(self.start_button_clicked)

        # Make buttons bigger
        start_btn.setMinimumHeight(50)
        setup_btn.setMinimumHeight(50)
        start_btn.setMinimumWidth(120)
        setup_btn.setMinimumWidth(120)

        # Optional styling
        start_btn.setStyleSheet("font-size: 16px; padding: 10px;")
        setup_btn.setStyleSheet("font-size: 16px; padding: 10px;")

        button_layout.addStretch(1)
        button_layout.addWidget(start_btn)
        button_layout.addWidget(setup_btn)
        button_layout.addStretch(1)

        left.addLayout(button_layout)  # 👈 buttons appear under image viewer

        # --- Right Side ---
        right = QVBoxLayout()
        self.roi_table = QTableWidget(0, 6)
        self.roi_table.setHorizontalHeaderLabels(
            ["No.", "X", "Y", "Local Score", "Class", "AI Score"]
        )
        self.roi_table.setStyleSheet("QHeaderView::section { color: black; }")
        header = self.roi_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.roi_table.verticalHeader().setVisible(False)
        self.roi_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.roi_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)

        right.addWidget(QLabel("Detected ROIs: "))
        right.addWidget(self.roi_table)

        # --- Combine Left and Right ---
        layout.addLayout(left, 6)
        layout.addLayout(right, 4)
        self.setLayout(layout)

    def start_button_clicked(self):
        try:
            # Get selected recipe
            selected_recipe = self.recipe_dropdown.currentText()
            if not selected_recipe:
                print("No recipe selected.")
                return

            # Build path to recipe.json
            recipe_path = os.path.join("recipe", selected_recipe, "recipe.json")
            if not os.path.exists(recipe_path):
                print(f"recipe.json not found in {recipe_path}")
                return

            # Read JSON
            with open(recipe_path, "r") as f:
                data = json.load(f)

            # Extract bowing_id
            bowing_id = data.get("bowing_id")
            if bowing_id is None:
                print("bowing_id not found in recipe.json")
                return

            print(f"bowing_id: {bowing_id}")

            # Send TCP command using bowing_id
            if self.server:
                # 1️⃣ First send
                msg = f"AB,1,47,1,{bowing_id},\r\n"
                self.server.send_message(msg)
                print("Sent command:", msg)

                # 2️⃣ Wait for client reply (blocking read from connection)
                if self.server.conn:
                    data = self.server.conn.recv(1024)  # wait for reply
                    if data:
                        reply_in = data.decode().strip()
                        print("Received from client:", reply_in)

                        # 3️⃣ Parse and respond
                        if reply_in.startswith("AB,1,47"):
                            parts = reply_in.split(",")
                            if len(parts) >= 5:
                                seq_plus = parts[3]  # SEQ+1
                                seq = parts[4]  # SEQ
                                a_values = parts[5:] if len(parts) > 5 else []

                                # Build response
                                reply_out = f"AB,1,45,{seq},{','.join(a_values)}\r\n"
                                self.server.send_message(reply_out)
                                print("Sent response:", reply_out)
                            else:
                                print("Invalid client reply format")
                        else:
                            print("Unexpected reply format")
                    else:
                        print("No reply received from client")

        except Exception as e:
            print("Error:", e)

    def load_recipes(self):
        """Populate dropdown with all recipe folders"""
        base = "recipe"
        if os.path.exists(base):
            folders = [
                f for f in os.listdir(base)
                if os.path.isdir(os.path.join(base, f))
            ]
            self.recipe_dropdown.clear()
            self.recipe_dropdown.addItems(folders)

    def on_recipe_selected(self, index):
        """Handle when user selects a recipe"""
        base = "recipe"
        if index < 0:
            return
        selected_recipe = self.recipe_dropdown.currentText()
        full_path = os.path.join(base, selected_recipe)
        print("User selected recipe:", full_path)
        # 🔹 Now you can set `recipe_path` and `crop_path` here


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


def main():
    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("Main")
    window.setGeometry(0, 0, 1000, 800)
    window.setStyleSheet("background-color: #1e1e1e; color: white; font-size: 14px;")

    central_widget = QWidget()
    main_layout = QHBoxLayout(central_widget)

    # 🔹 Add your serverMain widget
    server = serverMain()
    main_layout.addWidget(server)

    window.setCentralWidget(central_widget)
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
