import sys
import cv2
import torch
from PyQt5.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
from ultralytics import YOLO

class ObjectDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLOv8 目标识别界面")
        self.setGeometry(200, 200, 800, 600)

        # 加载模型（你可以替换成自己的路径）
        self.model = YOLO("yolov8n.pt")  # 例如 yolov8n.pt 或你的 best.pt

        self.label = QLabel("摄像头画面")
        self.label.setAlignment(Qt.AlignCenter)

        self.button_start = QPushButton("开始识别")
        self.button_stop = QPushButton("停止识别")

        self.button_start.clicked.connect(self.start_detection)
        self.button_stop.clicked.connect(self.stop_detection)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.button_start)
        layout.addWidget(self.button_stop)
        self.setLayout(layout)

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

    def start_detection(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def stop_detection(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.label.clear()

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            return

        # YOLOv8 模型推理
        results = self.model(frame)[0]

        # 绘制识别框
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = box.conf[0].item()
            label = f"{self.model.names[cls]} {conf:.2f}"

            # 绘图
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 转换为 Qt 显示格式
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
