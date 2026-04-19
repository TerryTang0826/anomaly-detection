import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import yaml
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


class SceneDetector:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.project_root = self.base_dir.parent
        self.config = self.load_config()
        self.scenes = self.config.get("scenes", {})
        if not self.scenes:
            raise RuntimeError("config.yaml is missing 'scenes' definitions.")

        app_cfg = self.config.get("app", {})
        self.model = None
        self.current_scene = None
        self.rule_engine = RuleEngine(
            default_window_seconds=app_cfg.get("default_rule_window_seconds", 10),
            default_cooldown_seconds=app_cfg.get("default_rule_cooldown_seconds", 30),
        )

        default_scene = app_cfg.get("default_scene")
        if default_scene not in self.scenes:
            default_scene = next(iter(self.scenes))
        self.load_scene(default_scene)

    def load_config(self):
        candidate_paths = [
            self.base_dir / "config.yaml",
            self.project_root / "code" / "config.yaml",
            self.project_root / "config.yaml",
        ]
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

    def load_scene(self, scene_name):
        scene_cfg = self.scenes[scene_name]
        model_path = self.resolve_path(scene_cfg["model_path"])
        self.model = YOLO(str(model_path))
        self.current_scene = scene_name
        self.rule_engine.reset()

        class_names = scene_cfg.get("class_names", {})
        if class_names:
            self.model.model.names = {int(k): v for k, v in class_names.items()}

    def reset_rules(self):
        self.rule_engine.reset()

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

    def detect_image(self, frame):
        """图片检测：返回带框图片 + 标签 + 告警"""
        results = self.model(frame)[0]
        labels = self.get_detected_labels(results)
        alerts = self.evaluate_rules(labels, is_video=False)
        annotated = results.plot()
        annotated = self.draw_alerts_on_frame(annotated, alerts)
        return {
            "annotated_image": annotated,
            "labels": labels,
            "alerts": alerts,
        }

    def detect_frame(self, frame):
        """实时帧检测：返回 boxes + 标签 + 告警（供前端画框）"""
        results = self.model(frame)[0]
        labels = self.get_detected_labels(results)
        alerts = self.evaluate_rules(labels, is_video=True)

        boxes = []
        if results.boxes is not None:
            names = getattr(results, "names", None) or getattr(self.model, "names", {})
            for box in results.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                boxes.append({
                    "x1": float(xyxy[0]),
                    "y1": float(xyxy[1]),
                    "x2": float(xyxy[2]),
                    "y2": float(xyxy[3]),
                    "label": label,
                    "conf": round(conf, 3),
                })

        return {
            "boxes": boxes,
            "labels": labels,
            "alerts": alerts,
        }

    def detect_frame_full(self, frame):
        """视频帧检测：返回后端画好的图片 + 标签 + 告警"""
        results = self.model(frame)[0]
        labels = self.get_detected_labels(results)
        alerts = self.evaluate_rules(labels, is_video=True)
        annotated = results.plot()
        annotated = self.draw_alerts_on_frame(annotated, alerts)
        return {
            "annotated_frame": annotated,
            "labels": labels,
            "alerts": alerts,
        }
