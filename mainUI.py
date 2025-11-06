import sys
from PyQt6.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QStackedWidget, QMainWindow
)

from sidebarUI import create_sidebar
from acquisitionUI import AcquisitionPage
from create_templateUI import CreateTemplate
from generate_datasetUI import GenerateDataset
from trainingUI import TrainingPage
from inferenceUI import InferencePage
from resultUI import ShowResult

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Main")
        self.setGeometry(0, 0, 1000, 800)

        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)

        # === Left Sidebar (Fixed) ===
        sidebar_widget = QWidget()
        sidebar_layout = QVBoxLayout(sidebar_widget)
        sidebar_layout.addLayout(self.create_sidebar())
        sidebar_layout.addStretch()
        sidebar_widget.setFixedWidth(300)

        # === Right Panel (Dynamic Pages) ===
        self.main_stack = QStackedWidget()
        self.main_stack.addWidget(AcquisitionPage())  # index 0
        self.main_stack.addWidget(CreateTemplate())  # index 1
        self.main_stack.addWidget(GenerateDataset())  # index 2
        self.main_stack.addWidget(TrainingPage())  # index 3
        self.main_stack.addWidget(InferencePage())  # index 4
        self.main_stack.addWidget(ShowResult())  # index 5
        self.main_stack.setCurrentIndex(0)

        # Add to layout
        main_layout.addWidget(sidebar_widget)
        main_layout.addWidget(self.main_stack, 1)

        self.setCentralWidget(central_widget)

    def create_sidebar(self):
        return create_sidebar(self.handle_sidebar_click)

    def handle_sidebar_click(self, page_key):
        index_map = {
            "acquisition": 0,
            "localization_template": 1,
            "localization_generate": 2,
            "training": 3,
            "inference": 4,
            "result": 5
        }

        current_index = self.main_stack.currentIndex()
        target_index = index_map.get(page_key)

        if target_index is not None and target_index != current_index:
            self.main_stack.setCurrentIndex(target_index)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
