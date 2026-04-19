import sys
import cv2
import torch
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QWidget, QFileDialog
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO


class ObjectDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLOv8 智能识别系统")
        self.setGeometry(200, 100, 1000, 700)
        self.setStyleSheet("background-color: #f0f2f5;")

        # 加载模型
        self.model = YOLO("last/last.pt")

        # 标题
        self.title = QLabel("YOLOv8 智能目标识别")
        self.title.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        self.title.setAlignment(Qt.AlignCenter)

        # 显示画面
        self.label = QLabel("等待输入...")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("background-color: white; border: 2px solid #ccc;")
        self.label.setFixedSize(800, 500)

        # 按钮
        self.button_cam = QPushButton("打开摄像头识别")
        self.button_video = QPushButton("选择视频识别")
        self.button_image = QPushButton("选择图片识别")
        self.button_stop = QPushButton("停止识别")

        for btn in [self.button_cam, self.button_video, self.button_image, self.button_stop]:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #4CAF50;
                    color: white;
                    padding: 10px;
                    border-radius: 8px;
                    font-size: 14px;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """)

        # 绑定事件
        self.button_cam.clicked.connect(self.start_camera)
        self.button_video.clicked.connect(self.start_video)
        self.button_image.clicked.connect(self.detect_image)
        self.button_stop.clicked.connect(self.stop_detection)

        # 布局
        button_layout = QHBoxLayout()
        button_layout.addWidget(self.button_cam)
        button_layout.addWidget(self.button_video)
        button_layout.addWidget(self.button_image)
        button_layout.addWidget(self.button_stop)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.title)
        main_layout.addWidget(self.label)
        main_layout.addLayout(button_layout)
        self.setLayout(main_layout)

        # 定时器
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.source_type = None  # "camera" 或 "video"

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.source_type = "camera"
        self.timer.start(30)

    def start_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.source_type = "video"
            self.timer.start(30)

    def detect_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片文件", "", "Image Files (*.jpg *.png)")
        if file_path:
            frame = cv2.imread(file_path)
            results = self.model(frame)[0]
            annotated = results.plot()
            self.show_frame(annotated)

    def stop_detection(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.label.setText("等待输入...")

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return
        results = self.model(frame)[0]
        annotated = results.plot()
        self.show_frame(annotated)

    def show_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(QPixmap.fromImage(qt_image).scaled(
            self.label.width(), self.label.height(), Qt.KeepAspectRatio))

    def closeEvent(self, event):
        self.stop_detection()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ObjectDetectionApp()
    window.show()
    sys.exit(app.exec_())
