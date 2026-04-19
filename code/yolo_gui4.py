import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import yaml
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO


class RuleEngine:
    def __init__(self, default_window_seconds=10, default_cooldown_seconds=30):
        self.default_window_seconds = default_window_seconds
        self.default_cooldown_seconds = default_cooldown_seconds
        self.history = deque()
        self.last_trigger_times = {}

    def reset(self):
        self.history.clear()
        self.last_trigger_times.clear()

    def update(self, labels, timestamp=None):
        timestamp = timestamp if timestamp is not None else time.time()
        self.history.append((timestamp, Counter(labels)))
        self.prune(timestamp)

    def prune(self, now=None, window_seconds=None):
        now = now if now is not None else time.time()
        max_window = window_seconds if window_seconds is not None else self.default_window_seconds
        while self.history and now - self.history[0][0] > max_window:
            self.history.popleft()

    @staticmethod
    def _matches_rule(label_counts, rule):
        labels = set(label_counts.keys())
        rule_type = rule.get("type", "all")
        required = set(rule.get("labels", []))
        excluded = set(rule.get("exclude_labels", []))
        if not required and rule_type != "count_compare":
            return False
        if excluded & labels:
            return False
        if rule_type == "count_compare":
            label_a = rule.get("label_a")
            label_b = rule.get("label_b")
            operator = rule.get("operator", "<")
            min_b = int(rule.get("min_b", 1))
            if not label_a or not label_b:
                return False
            count_a = int(label_counts.get(label_a, 0))
            count_b = int(label_counts.get(label_b, 0))
            if count_b < min_b:
                return False
            if operator == "<":
                return count_a < count_b
            if operator == "<=":
                return count_a <= count_b
            if operator == ">":
                return count_a > count_b
            if operator == ">=":
                return count_a >= count_b
            if operator == "==":
                return count_a == count_b
            return False
        if rule_type == "any":
            return bool(required & labels)
        return required.issubset(labels)

    def evaluate(self, rules, timestamp=None):
        now = timestamp if timestamp is not None else time.time()
        alerts = []
        for rule in rules:
            window_seconds = float(rule.get("window_seconds", self.default_window_seconds))
            trigger_seconds = float(rule.get("trigger_seconds", 0))
            cooldown_seconds = float(rule.get("cooldown_seconds", self.default_cooldown_seconds))

            samples = [(ts, label_counts) for ts, label_counts in self.history if now - ts <= window_seconds]
            if not samples:
                continue

            positive_count = sum(
                1 for _, label_counts in samples if self._matches_rule(label_counts, rule)
            )
            total_count = len(samples)
            active_seconds = window_seconds * (positive_count / total_count) if total_count else 0.0
            matched_now = self._matches_rule(samples[-1][1], rule)

            if active_seconds < trigger_seconds:
                continue

            rule_name = rule.get("name", "unnamed_rule")
            last_trigger = self.last_trigger_times.get(rule_name, 0)
            is_new_trigger = (now - last_trigger) >= cooldown_seconds
            if is_new_trigger:
                self.last_trigger_times[rule_name] = now

            alerts.append(
                {
                    "name": rule_name,
                    "display_name": rule.get("display_name", rule_name),
                    "overlay_text": rule.get("overlay_text", rule_name),
                    "description": rule.get("description", rule_name),
                    "active_seconds": active_seconds,
                    "window_seconds": window_seconds,
                    "trigger_seconds": trigger_seconds,
                    "matched_now": matched_now,
                    "is_new_trigger": is_new_trigger,
                }
            )
        return alerts


class ObjectDetectionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.base_dir = self.get_base_dir()
        self.project_root = self.base_dir.parent
        self.config = self.load_config()
        self.scenes = self.config.get("scenes", {})
        if not self.scenes:
            raise RuntimeError("config.yaml is missing 'scenes' definitions.")

        app_cfg = self.config.get("app", {})
        app_title = app_cfg.get("title", "YOLOv8 分场景智能识别系统")
        self.setWindowTitle(app_title)
        self.setGeometry(200, 100, 1180, 760)
        self.setStyleSheet("background-color: #f0f2f5;")

        self.model = None
        self.current_scene = None
        self.rule_engine = RuleEngine(
            default_window_seconds=app_cfg.get("default_rule_window_seconds", 10),
            default_cooldown_seconds=app_cfg.get("default_rule_cooldown_seconds", 30),
        )

        self.title = QLabel(app_title)
        self.title.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        self.title.setAlignment(Qt.AlignCenter)

        self.scene_label = QLabel("选择识别场景：")
        self.scene_label.setFont(QFont("Microsoft YaHei", 12))
        self.scene_select = QComboBox()
        self.scene_select.addItems(list(self.scenes.keys()))
        self.scene_select.currentTextChanged.connect(self.load_model)

        scene_layout = QHBoxLayout()
        scene_layout.addWidget(self.scene_label)
        scene_layout.addWidget(self.scene_select)
        scene_layout.addStretch()

        self.label = QLabel("等待选择场景与输入...")
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet("background-color: white; border: 2px solid #ccc;")
        self.label.setFixedSize(800, 520)

        self.status_label = QLabel("当前检测：无")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("background-color: white; border: 1px solid #ccc; padding: 8px;")

        self.alert_label = QLabel("异常告警：无")
        self.alert_label.setWordWrap(True)
        self.alert_label.setStyleSheet("background-color: #fff3cd; border: 1px solid #e0c36d; padding: 8px;")

        self.button_cam = QPushButton("打开摄像头识别")
        self.button_video = QPushButton("选择视频识别")
        self.button_image = QPushButton("选择图片识别")
        self.button_stop = QPushButton("停止识别")

        for btn in [self.button_cam, self.button_video, self.button_image, self.button_stop]:
            btn.setStyleSheet(
                """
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
                """
            )

        self.button_cam.clicked.connect(self.start_camera)
        self.button_video.clicked.connect(self.start_video)
        self.button_image.clicked.connect(self.detect_image)
        self.button_stop.clicked.connect(self.stop_detection)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.button_cam)
        button_layout.addWidget(self.button_video)
        button_layout.addWidget(self.button_image)
        button_layout.addWidget(self.button_stop)

        info_layout = QVBoxLayout()
        info_layout.addWidget(self.status_label)
        info_layout.addWidget(self.alert_label)
        info_layout.addStretch()

        content_layout = QHBoxLayout()
        content_layout.addWidget(self.label)
        content_layout.addLayout(info_layout)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.title)
        main_layout.addLayout(scene_layout)
        main_layout.addLayout(content_layout)
        main_layout.addLayout(button_layout)
        self.setLayout(main_layout)

        self.cap = None
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        default_scene = app_cfg.get("default_scene")
        if default_scene not in self.scenes:
            default_scene = next(iter(self.scenes))
        self.scene_select.setCurrentText(default_scene)
        self.load_model(default_scene)

    @staticmethod
    def get_base_dir():
        if getattr(sys, "frozen", False):
            return Path(sys.executable).resolve().parent
        return Path(__file__).resolve().parent

    def load_config(self):
        candidate_paths = [self.base_dir / "config.yaml", self.project_root / "config.yaml"]
        for config_path in candidate_paths:
            if config_path.exists():
                with config_path.open("r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
        raise RuntimeError(f"config.yaml not found in: {candidate_paths}")

    def resolve_path(self, path_str):
        path_obj = Path(path_str)
        if path_obj.is_absolute():
            return path_obj if path_obj.exists() else None

        candidates = [self.base_dir / path_obj, self.project_root / path_obj]
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()
        return candidates[0].resolve()

    def load_model(self, scene_name):
        try:
            self.stop_detection(reset_scene_text=False)
            scene_cfg = self.scenes[scene_name]
            model_path = self.resolve_path(scene_cfg["model_path"])
            self.model = YOLO(str(model_path))
            self.current_scene = scene_name
            self.rule_engine.reset()

            class_names = scene_cfg.get("class_names", {})
            if class_names:
                self.model.model.names = {int(k): v for k, v in class_names.items()}

            self.status_label.setText("当前检测：无")
            self.alert_label.setText("异常告警：无")
            self.label.setText(f"已加载 {scene_name} 模型：{model_path}")
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", f"无法加载模型：{e}")
            self.model = None

    def get_scene_rules(self):
        if not self.current_scene:
            return []
        return self.scenes.get(self.current_scene, {}).get("rules", [])

    def get_detected_labels(self, result):
        labels = []
        names = getattr(result, "names", None) or getattr(self.model, "names", {})
        if result.boxes is None:
            return labels
        for cls_tensor in result.boxes.cls:
            cls_id = int(cls_tensor.item())
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            labels.append(str(label))
        return labels

    def evaluate_rules(self, labels, is_video):
        rules = self.get_scene_rules()
        if not rules:
            return []

        if is_video:
            self.rule_engine.update(labels)
            return self.rule_engine.evaluate(rules)

        alerts = []
        label_counts = Counter(labels)
        for rule in rules:
            if RuleEngine._matches_rule(label_counts, rule):
                rule_name = rule.get("name", "unnamed_rule")
                alerts.append(
                    {
                        "name": rule_name,
                        "display_name": rule.get("display_name", rule_name),
                        "overlay_text": rule.get("overlay_text", rule_name),
                        "description": rule.get("description", rule_name),
                        "active_seconds": 0,
                        "window_seconds": float(rule.get("window_seconds", 0)),
                        "trigger_seconds": float(rule.get("trigger_seconds", 0)),
                        "matched_now": True,
                        "is_new_trigger": True,
                    }
                )
        return alerts

    def update_status_panel(self, labels, alerts, is_video):
        if labels:
            label_counts = {}
            for label in labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            summary = "，".join(f"{label} x{count}" for label, count in sorted(label_counts.items()))
        else:
            summary = "无"
        self.status_label.setText(f"当前检测：{summary}")

        if not alerts:
            self.alert_label.setText("异常告警：无")
            return

        alert_texts = []
        for alert in alerts:
            display_name = alert.get("display_name", alert["name"])
            if is_video:
                alert_texts.append(
                    f"{display_name} ({alert['active_seconds']:.1f}s/{alert['trigger_seconds']:.1f}s)"
                )
            else:
                alert_texts.append(display_name)
        summary = "；".join(alert_texts)
        self.alert_label.setText(f"异常告警：{summary}")

    def draw_alerts_on_frame(self, frame, alerts):
        if not alerts:
            return frame
        annotated = frame.copy()
        for idx, alert in enumerate(alerts):
            overlay_text = str(alert.get("overlay_text", alert["name"]))
            text = f"ALERT: {overlay_text}"
            y = 30 + idx * 30
            cv2.putText(
                annotated,
                text,
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
        return annotated

    def start_camera(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
        self.rule_engine.reset()
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def start_video(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.rule_engine.reset()
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def detect_image(self):
        if not self.model:
            QMessageBox.warning(self, "提示", "请先选择并加载模型！")
            return
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片文件", "", "Image Files (*.jpg *.png)")
        if file_path:
            frame = cv2.imread(file_path)
            results = self.model(frame)[0]
            labels = self.get_detected_labels(results)
            alerts = self.evaluate_rules(labels, is_video=False)
            annotated = results.plot()
            annotated = self.draw_alerts_on_frame(annotated, alerts)
            self.update_status_panel(labels, alerts, is_video=False)
            self.show_frame(annotated)

    def stop_detection(self, reset_scene_text=True):
        self.timer.stop()
        if self.cap:
            self.cap.release()
        self.cap = None
        self.rule_engine.reset()
        self.status_label.setText("当前检测：无")
        self.alert_label.setText("异常告警：无")
        if reset_scene_text:
            self.label.setText("等待输入...")

    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return
        results = self.model(frame)[0]
        labels = self.get_detected_labels(results)
        alerts = self.evaluate_rules(labels, is_video=True)
        annotated = results.plot()
        annotated = self.draw_alerts_on_frame(annotated, alerts)
        self.update_status_panel(labels, alerts, is_video=True)
        self.show_frame(annotated)

    def show_frame(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.label.setPixmap(
            QPixmap.fromImage(qt_image).scaled(
                self.label.width(), self.label.height(), Qt.KeepAspectRatio
            )
        )

    def closeEvent(self, event):
        self.stop_detection()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ObjectDetectionApp()
    window.show()
    sys.exit(app.exec_())
