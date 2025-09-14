from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QVBoxLayout, QLabel, QPushButton
from PyQt6.QtGui import QFont


def create_sidebar(callback):
    sidebar = QVBoxLayout()
    sidebar.setSpacing(10)
    sidebar.setContentsMargins(10, 20, 10, 20)

    sections = [
        ("1 Image Acquisition", [
            ("Acquisition Settings", "acquisition")
        ]),
        ("2 Localization", [
            ("Create Template", "localization_template"),
            ("Generate Dataset", "localization_generate")
        ]),
        ("3 Classification", [
            ("Create Class and Split", "classification"),
            ("Training and Validation", "training"),
            ("Inference", "inference")
        ]),
        ("4 Evaluation", [
            ("Result", "result")
        ])
    ]

    for section_title, sub_items in sections:
        header = QLabel(section_title)
        header.setFont(QFont('Arial', 10, QFont.Weight.Bold))
        header.setStyleSheet("color: #ddd; padding-top: 10px;")
        sidebar.addWidget(header)

        for text, key in sub_items:
            btn = QPushButton(f"   {text}")  # Indented sub-button
            btn.setStyleSheet("""
                QPushButton {
                    color: #aaa;
                    font-size: 13px;
                    padding: 4px 0;
                    background: none;
                    border: none;
                    text-align: left;
                }
                QPushButton:hover {
                    color: #fff;
                    text-decoration: underline;
                }
            """)
            btn.setFont(QFont('Arial', 9))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _, k=key: callback(k))
            sidebar.addWidget(btn)

    sidebar.addStretch()
    return sidebar
