import sys
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QStackedWidget, QMainWindow
)

from sidebar import create_sidebar
from page_acquisition import AcquisitionPage
from page_create_template import CreateTemplate
from page_generate_dataset import GenerateDataset
from page_classification import ClassificationPage
from page_training import TrainingPage
from page_inference import InferencePage
from page_result import ShowResult

# Global stack for right panel
main_stack = None


def handle_sidebar_click(page_key):
    index_map = {
        "acquisition": 0,
        "localization_template": 1,
        "localization_generate": 2,
        "classification": 3,
        "training": 4,
        "inference": 5,
        "result": 6
    }

    current_index = main_stack.currentIndex()
    target_index = index_map.get(page_key)

    if target_index is not None and target_index != current_index:
        # If leaving the generate_dataset page (index 2)
        if current_index == 2:
            dataset_page = GenerateDataset()
            dataset_page.reset_state()

        main_stack.setCurrentIndex(target_index)


def main():
    global main_stack
    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("Main")
    window.setStyleSheet("background-color: #1e1e1e; color: white; font-size: 14px;")

    central_widget = QWidget()
    main_layout = QHBoxLayout(central_widget)

    # === Left Sidebar (Fixed) ===
    sidebar_widget = QWidget()
    sidebar_layout = QVBoxLayout(sidebar_widget)
    sidebar_layout.addLayout(create_sidebar(handle_sidebar_click))
    sidebar_layout.addStretch()
    sidebar_widget.setFixedWidth(300)
    sidebar_widget.setStyleSheet("background-color: #252526;")

    # === Right Panel (Dynamic Pages) ===
    main_stack = QStackedWidget()
    main_stack.addWidget(AcquisitionPage())  # index 0
    main_stack.addWidget(CreateTemplate())  # index 1
    main_stack.addWidget(GenerateDataset())  # index 2
    main_stack.addWidget(ClassificationPage(handle_sidebar_click))  # index 3
    main_stack.addWidget(TrainingPage(handle_sidebar_click))  # index 4
    main_stack.addWidget(InferencePage())  # index 5
    main_stack.addWidget(ShowResult())  # index 6
    main_stack.setCurrentIndex(0)

    # Add to layout
    main_layout.addWidget(sidebar_widget)
    main_layout.addWidget(main_stack, 1)

    window.setCentralWidget(central_widget)
    window.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()


