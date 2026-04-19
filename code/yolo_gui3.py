import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QFileDialog, QComboBox, QMessageBox
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO


class ObjectDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("YOLOv8 分场景智能识别系统")
        self.setGeometry(200, 100, 1000, 700)
        self.setStyleSheet("background-color: #f0f2f5;")

        # 当前模型
        self.model = None
        self.current_scene = None

        # 模型路径映射
        self.models = {
            "水域": "models/water/weights/best.pt",
            "林地": "models/last/last.pt",

            "工地": "models/construction/weights/last.pt"
        }

        # 标题
        self.title = QLabel("YOLOv8 分场景智能目标识别系统")
        self.title.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        self.title.setAlignment(Qt.AlignCenter)

        # 场景选择下拉框
        self.scene_label = QLabel("选择识别场景：")
        self.scene_label.setFont(QFont("Microsoft YaHei", 12))
        self.scene_select = QComboBox()
        self.scene_select.addItems(["水域", "林地", "工地"])
        self.scene_select.currentTextChanged.connect(self.load_model)

        scene_layout = QHBoxLayout()
        scene_layout.addWidget(self.scene_label)
        scene_layout.addWidget(self.scene_select)
        scene_layout.addStretch()

        # 显示画面
        self.label = QLabel("等待选择场景与输入...")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("background-color: white; border: 2px solid #ccc;")
        self.label.setFixedSize(800, 500)

        # 控制按钮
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
        main_layout.addLayout(scene_layout)
        main_layout.addWidget(self.label)
        main_layout.addLayout(button_layout)
        self.setLayout(main_layout)

        # 定时器与视频流
        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.source_type = None

        # 初始化默认场景
        self.load_model("水域")

    def load_model(self, scene_name):
        """根据场景选择加载对应模型"""
        try:
            model_path = self.models[scene_name]
            self.model = YOLO(model_path)
            self.current_scene = scene_name
            self.label.setText(f"✅ 已加载 {scene_name} 模型：{model_path}")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", f"无法加载模型：{e}")
            self.model = None

    def start_camera(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
        self.cap = cv2.VideoCapture(0)
        self.source_type = "camera"
        self.timer.start(30)

    def start_video(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.source_type = "video"
            self.timer.start(30)

    def detect_image(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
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
