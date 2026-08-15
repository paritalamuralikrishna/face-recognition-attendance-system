import sys
import subprocess
import webbrowser
import os
import shutil

from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton,
    QLabel, QHBoxLayout, QTextEdit, QFrame,
    QInputDialog, QMessageBox
)
from PyQt6.QtCore import Qt


# ---------------- THEME ----------------
SIDEBAR = "#111827"
MAIN_BG = "#0f172a"
CARD = "#1f2937"
ACCENT = "#38bdf8"
TEXT = "white"


class Dashboard(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("AI Face Attendance System")
        self.setGeometry(100, 100, 1200, 700)
        self.setStyleSheet(f"background-color:{MAIN_BG}; color:{TEXT};")

        self.init_ui()

    # ---------------- UI ----------------
    def init_ui(self):
        main_layout = QHBoxLayout(self)

        # ---------- SIDEBAR ----------
        sidebar = QVBoxLayout()
        sidebar_frame = QFrame()
        sidebar_frame.setStyleSheet(f"background-color:{SIDEBAR};")
        sidebar_frame.setLayout(sidebar)

        title = QLabel("SMART AI")
        title.setStyleSheet(f"color:{ACCENT}; font-size:20px; font-weight:bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sidebar.addWidget(title)

        sidebar.addSpacing(30)

        btn_register = self.create_btn("📸 Register Face", self.run_register)
        btn_attendance = self.create_btn("🎯 Start Attendance", self.run_attendance)
        btn_web = self.create_btn("🌐 Attendance Report", self.open_web)
        btn_delete = self.create_btn("❌ Delete Person", self.delete_person)
        btn_clear = self.create_btn("🧹 Clear All Data", self.clear_data)

        sidebar.addWidget(btn_register)
        sidebar.addWidget(btn_attendance)
        sidebar.addWidget(btn_web)
        sidebar.addWidget(btn_delete)
        sidebar.addWidget(btn_clear)

        sidebar.addStretch()

        # ---------- MAIN CONTENT ----------
        content_layout = QVBoxLayout()

        header = QLabel("AI FACE ATTENDANCE DASHBOARD")
        header.setStyleSheet("font-size:22px; font-weight:bold;")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)

        content_layout.addWidget(header)

        # Cards
        cards_layout = QHBoxLayout()
        cards_layout.addWidget(self.card("Register Face", "Capture face images"))
        cards_layout.addWidget(self.card("Attendance", "Auto detect & mark"))
        cards_layout.addWidget(self.card("Reports", "View attendance logs"))
        cards_layout.addWidget(self.card("Manage Data", "Delete / Reset dataset"))

        content_layout.addLayout(cards_layout)

        # Logs
        self.log_box = QTextEdit()
        self.log_box.setStyleSheet("background-color:#020617; color:lime;")
        self.log_box.setReadOnly(True)

        content_layout.addWidget(self.log_box)

        # ---------- ADD ----------
        main_layout.addWidget(sidebar_frame, 1)
        main_layout.addLayout(content_layout, 4)

        self.log("System Ready ✔")

    # ---------------- COMPONENTS ----------------
    def create_btn(self, text, func):
        btn = QPushButton(text)
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color:{SIDEBAR};
                color:white;
                padding:12px;
                border:none;
                text-align:left;
                font-size:14px;
            }}
            QPushButton:hover {{
                background-color:#2563eb;
            }}
        """)
        btn.clicked.connect(func)
        return btn

    def card(self, title, desc):
        frame = QFrame()
        frame.setStyleSheet(f"background-color:{CARD}; padding:15px; border-radius:8px;")

        layout = QVBoxLayout()

        label_title = QLabel(title)
        label_title.setStyleSheet(f"color:{ACCENT}; font-weight:bold; font-size:15px;")

        label_desc = QLabel(desc)
        label_desc.setWordWrap(True)

        layout.addWidget(label_title)
        layout.addWidget(label_desc)
        frame.setLayout(layout)

        return frame

    # ---------------- LOG ----------------
    def log(self, msg):
        self.log_box.append(msg)

    # ---------------- ACTIONS ----------------
    def run_register(self):
        self.log("📸 Opening Face Registration...")
        subprocess.run([sys.executable, "get_faces_from_camera_tkinter.py"])
        subprocess.Popen([sys.executable, "features_extraction_to_csv.py"])


    def run_attendance(self):
        self.log("🎯 Starting Attendance...")

        # subprocess.run([sys.executable, "features_extraction_to_csv.py"])
        subprocess.Popen([sys.executable, "attendance_taker.py"])

    def open_web(self):
        self.log("🌐 Opening Attendance Report...")
        subprocess.Popen([sys.executable, "app.py"])
        webbrowser.open("http://127.0.0.1:5000")

    # ---------------- DELETE PERSON ----------------
    def delete_person(self):
        name, ok = QInputDialog.getText(self, "Delete Person", "Enter person name:")

        if ok and name:
            base_path = "data/data_faces_from_camera"
            found = False

            for folder in os.listdir(base_path):
                # folder example: person_2_kalyan
                if folder.endswith(f"_{name}"):
                    full_path = os.path.join(base_path, folder)
                    shutil.rmtree(full_path)
                    self.log(f"❌ Deleted: {folder}")
                    found = True
                    break

            if not found:
                self.log("⚠ Person not found")

    # ---------------- CLEAR DATA ----------------
    def clear_data(self):
        reply = QMessageBox.question(
            self, "Confirm",
            "Delete ALL face data?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.log("🧹 Clearing all dataset...")

            if os.path.exists("data/data_faces_from_camera"):
                shutil.rmtree("data/data_faces_from_camera")

            os.makedirs("data/data_faces_from_camera")

            self.log("✅ All Data Cleared")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Dashboard()
    window.show()
    sys.exit(app.exec())