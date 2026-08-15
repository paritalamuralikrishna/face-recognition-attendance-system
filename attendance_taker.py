# FACE RECOGNITION WITH UI (CLEAN UI VERSION)

import dlib
import numpy as np
import cv2
import os
import pandas as pd
import logging
import sqlite3
import datetime
import tkinter as tk
from PIL import Image, ImageTk

# ---------------- MODELS ----------------
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('data/data_dlib/shape_predictor_68_face_landmarks.dat')
face_reco_model = dlib.face_recognition_model_v1(
    "data/data_dlib/dlib_face_recognition_resnet_model_v1.dat"
)

# ---------------- DB ----------------
conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    name TEXT,
    time TEXT,
    date DATE,
    UNIQUE(name, date)
)
""")
conn.commit()
conn.close()


class FaceRecognizerUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Smart Attendance System")
        self.root.geometry("1100x600")
        self.root.configure(bg="#1e1e2f")

        # Camera
        self.cap = cv2.VideoCapture(0)

        # Data
        self.face_features_known_list = []
        self.face_name_known_list = []
        self.face_data_available = False
        self.status_text = "No Faces Registered"

        self.load_database()
        self.build_ui()
        self.status.config(text=self.status_text)

        self.update_frame()
        self.root.mainloop()

    # ---------------- UI ----------------
    def build_ui(self):
        main = tk.Frame(self.root, bg="#1e1e2f")
        main.pack(fill=tk.BOTH, expand=True)

        # LEFT (Camera)
        left = tk.Frame(main, bg="#1e1e2f")
        left.pack(side=tk.LEFT, padx=10, pady=10)

        self.video_label = tk.Label(left, bg="black")
        self.video_label.pack()

        # RIGHT PANEL
        right = tk.Frame(main, bg="#2a2a40", width=350)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=10)
        right.pack_propagate(False)

        tk.Label(right, text="Face Recognition",
                 font=("Helvetica", 18, "bold"),
                 bg="#2a2a40", fg="#4fd1c5").pack(pady=15)

        self.face_label = tk.Label(right, text="Faces: 0",
                                   bg="#2a2a40", fg="white")
        self.face_label.pack(anchor="w", padx=15, pady=5)

        # STATUS (RIGHT PANEL ONLY)
        self.status = tk.Label(
            right,
            text=self.status_text,
            bg="#2a2a40",
            fg="#ff4d4d",
            font=("Helvetica", 12, "bold"),
            wraplength=300
        )
        self.status.pack(pady=20, padx=15)

    # ---------------- LOAD DATABASE ----------------
    def load_database(self):
        csv_path = "data/features_all.csv"

        if not os.path.exists(csv_path) or os.stat(csv_path).st_size == 0:
            print("⚠ No feature data found")
            self.face_data_available = False
            self.status_text = "No Faces Registered"
            return

        try:
            csv_rd = pd.read_csv(csv_path, header=None)

            if csv_rd.empty:
                print("⚠ CSV is empty")
                self.face_data_available = False
                self.status_text = "No Faces Registered"
                return

            for i in range(csv_rd.shape[0]):
                self.face_name_known_list.append(csv_rd.iloc[i][0])
                self.face_features_known_list.append(
                    np.array(csv_rd.iloc[i][1:], dtype=float)
                )

            self.face_data_available = True
            self.status_text = "System Ready"

        except Exception as e:
            print("⚠ Error reading CSV:", e)
            self.face_data_available = False
            self.status_text = "No Faces Registered"

    # ---------------- DISTANCE ----------------
    def euclidean(self, f1, f2):
        return np.linalg.norm(f1 - f2)

    # ---------------- ATTENDANCE ----------------
    def mark_attendance(self, name):
        if name in ["Unknown"]:
            return

        date = datetime.datetime.now().strftime('%Y-%m-%d')
        time_now = datetime.datetime.now().strftime('%H:%M:%S')

        conn = sqlite3.connect("attendance.db")
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM attendance WHERE name=? AND date=?",
            (name, date)
        )

        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO attendance VALUES (?, ?, ?)",
                (name, time_now, date)
            )
            conn.commit()
            self.status.config(text=f"Attendance Marked: {name}", fg="#00ff9f")

        conn.close()

    # ---------------- MAIN LOOP ----------------
    def update_frame(self):
        ret, frame = self.cap.read()

        if ret:
            frame = cv2.resize(frame, (640, 480))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            faces = detector(rgb)

            for face in faces:
                shape = predictor(rgb, face)
                descriptor = np.array(
                    face_reco_model.compute_face_descriptor(rgb, shape)
                )

                name = "Unknown"

                if self.face_data_available:
                    min_dist = 999

                    for i, known in enumerate(self.face_features_known_list):
                        dist = self.euclidean(descriptor, known)
                        if dist < min_dist:
                            min_dist = dist
                            name = self.face_name_known_list[i]

                    if min_dist < 0.4:
                        self.mark_attendance(name)
                    else:
                        name = "Unknown"
                else:
                    name = "Unknown"

                # Draw face box + name
                cv2.rectangle(rgb,
                              (face.left(), face.top()),
                              (face.right(), face.bottom()),
                              (0, 255, 0), 2)

                cv2.putText(rgb, name,
                            (face.left(), face.top() - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 0), 2)

            self.face_label.config(text=f"Faces: {len(faces)}")

            img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video_label.imgtk = img
            self.video_label.configure(image=img)

        self.root.after(20, self.update_frame)


# ---------------- RUN ----------------
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    FaceRecognizerUI()