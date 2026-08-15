import tkinter as tk
from tkinter import ttk, font as tkFont
from PIL import Image, ImageTk
import cv2
import numpy as np
import dlib
import os
import time

# -------------------- Face Detector --------------------
detector = dlib.get_frontal_face_detector()

# -------------------- UI THEME --------------------
BG_COLOR = "#1e1e2f"
PANEL_COLOR = "#2a2a40"
ACCENT = "#4fd1c5"
TEXT_COLOR = "#ffffff"

class FaceRegisterUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Smart Face Registration System")
        self.root.geometry("1100x650")
        self.root.configure(bg=BG_COLOR)

        # ---------------- State ----------------
        self.path = "data/data_faces_from_camera/"
        os.makedirs(self.path, exist_ok=True)

        self.existing_faces_cnt = 0
        self.current_face_dir = ""
        self.face_folder_created_flag = False

        self.current_frame_faces_cnt = 0
        self.ss_cnt = 0

        # FPS
        self.prev_time = time.time()
        self.fps = 0

        # Camera
        self.cap = cv2.VideoCapture(0)

        # Fonts
        self.title_font = tkFont.Font(family="Helvetica", size=18, weight="bold")

        self.build_ui()
        self.load_existing_count()
        self.update_frame()

        self.root.mainloop()

    # ---------------- UI ----------------
    def build_ui(self):
        main = tk.Frame(self.root, bg=BG_COLOR)
        main.pack(fill=tk.BOTH, expand=True)

        # LEFT
        left = tk.Frame(main, bg=BG_COLOR)
        left.pack(side=tk.LEFT, padx=15, pady=15)

        self.video_label = tk.Label(left, bg="black")
        self.video_label.pack()

        # RIGHT
        right = tk.Frame(main, bg=PANEL_COLOR, width=350)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=15, pady=15)
        right.pack_propagate(False)

        tk.Label(right, text="Face Registration", font=self.title_font,
                 bg=PANEL_COLOR, fg=ACCENT).pack(pady=15)

        self.fps_label = tk.Label(right, text="FPS: 0", bg=PANEL_COLOR, fg=TEXT_COLOR)
        self.fps_label.pack(anchor="w", padx=15)

        self.face_label = tk.Label(right, text="Faces: 0", bg=PANEL_COLOR, fg=TEXT_COLOR)
        self.face_label.pack(anchor="w", padx=15, pady=5)

        self.db_label = tk.Label(right, text="Database Faces: 0", bg=PANEL_COLOR, fg=TEXT_COLOR)
        self.db_label.pack(anchor="w", padx=15)

        ttk.Separator(right).pack(fill='x', pady=10)

        tk.Label(right, text="Name", bg=PANEL_COLOR, fg=TEXT_COLOR).pack(anchor="w", padx=15)
        self.name_entry = tk.Entry(right)
        self.name_entry.pack(fill='x', padx=15)

        tk.Button(right, text="Create Folder", bg=ACCENT, fg="black",
                  command=self.create_folder).pack(fill='x', padx=15, pady=5)

        tk.Button(right, text="Save Face", bg="#28a745", fg="white",
                  command=self.save_face).pack(fill='x', padx=15, pady=5)

        # ❌ Clear Data button removed

        self.status = tk.Label(right, text="Ready", bg=PANEL_COLOR, fg="yellow",
                               wraplength=300)
        self.status.pack(pady=20, padx=15)

    # ---------------- Load DB Count ----------------
    def load_existing_count(self):
        if os.path.exists(self.path):
            folders = os.listdir(self.path)
            self.existing_faces_cnt = len(folders)
        self.db_label.config(text=f"Database Faces: {self.existing_faces_cnt}")

    # ---------------- Folder ----------------
    def create_folder(self):
        name = self.name_entry.get().strip()
        self.existing_faces_cnt += 1

        if name:
            self.current_face_dir = f"{self.path}person_{self.existing_faces_cnt}_{name}"
        else:
            self.current_face_dir = f"{self.path}person_{self.existing_faces_cnt}"

        os.makedirs(self.current_face_dir, exist_ok=True)
        self.face_folder_created_flag = True
        self.ss_cnt = 0

        self.load_existing_count()
        self.status.config(text=f"Folder created: {self.current_face_dir}")

    # ---------------- Save Face ----------------
    def save_face(self):
        if not self.face_folder_created_flag:
            self.status.config(text="Create folder first")
            return

        if self.current_frame_faces_cnt != 1:
            self.status.config(text="Need exactly 1 face")
            return

        ret, frame = self.cap.read()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        faces = detector(frame)
        if len(faces) == 1:
            d = faces[0]
            face_img = frame[d.top():d.bottom(), d.left():d.right()]

            self.ss_cnt += 1
            path = f"{self.current_face_dir}/img_{self.ss_cnt}.jpg"
            cv2.imwrite(path, cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR))

            self.status.config(text=f"Saved {path}")

    # ---------------- Frame ----------------
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.resize(frame, (800, 600))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            faces = detector(frame)
            self.current_frame_faces_cnt = len(faces)

            for d in faces:
                cv2.rectangle(frame, (d.left(), d.top()), (d.right(), d.bottom()), (0, 255, 0), 2)

            # FPS
            current_time = time.time()
            diff = current_time - self.prev_time
            if diff > 0:
                self.fps = 1.0 / diff
            self.prev_time = current_time

            self.fps_label.config(text=f"FPS: {self.fps:.2f}")
            self.face_label.config(text=f"Faces: {len(faces)}")

            img = ImageTk.PhotoImage(Image.fromarray(frame))
            self.video_label.imgtk = img
            self.video_label.configure(image=img)

        self.root.after(20, self.update_frame)


# ---------------- Run ----------------
if __name__ == "__main__":
    FaceRegisterUI()