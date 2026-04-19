import base64
import os
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO, emit

from detector import SceneDetector

app = Flask(__name__)
app.config["SECRET_KEY"] = "yolo-web-secret-key"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

detector = SceneDetector()
video_stop_flag = threading.Event()

# 临时视频文件存储
TEMP_DIR = Path(__file__).resolve().parent / "temp"
TEMP_DIR.mkdir(exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/scenes")
def get_scenes():
    return jsonify({
        "scenes": list(detector.scenes.keys()),
        "current_scene": detector.current_scene,
    })


@app.route("/api/scene", methods=["POST"])
def switch_scene():
    data = request.get_json()
    scene = data.get("scene")
    try:
        detector.load_scene(scene)
        return jsonify({"success": True, "scene": scene})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/detect_image", methods=["POST"])
def detect_image():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    scene = request.form.get("scene", detector.current_scene)
    if scene and scene != detector.current_scene:
        detector.load_scene(scene)

    file_bytes = file.read()
    nparr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    result = detector.detect_image(frame)
    _, buffer = cv2.imencode(".jpg", result["annotated_image"])
    img_base64 = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "image": f"data:image/jpeg;base64,{img_base64}",
        "labels": result["labels"],
        "alerts": result["alerts"],
    })


@app.route("/api/upload_video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    ext = Path(file.filename).suffix or ".mp4"
    video_id = f"{uuid.uuid4().hex}{ext}"
    video_path = TEMP_DIR / video_id
    file.save(str(video_path))

    return jsonify({
        "success": True,
        "video_path": str(video_path),
        "video_id": video_id,
    })


@socketio.on("connect")
def handle_connect():
    print("[SocketIO] Client connected")


@socketio.on("disconnect")
def handle_disconnect():
    print("[SocketIO] Client disconnected")
    video_stop_flag.set()


@socketio.on("detect_frame")
def handle_detect_frame(data):
    """摄像头实时帧检测：前端传帧，后端返回 JSON 结果"""
    try:
        frame_data = data.get("frame")
        scene = data.get("scene")
        if scene and scene != detector.current_scene:
            detector.load_scene(scene)

        header, encoded = frame_data.split(",", 1)
        decoded = base64.b64decode(encoded)
        nparr = np.frombuffer(decoded, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            emit("error", {"message": "Failed to decode frame"})
            return

        result = detector.detect_frame(frame)
        emit("frame_result", {
            "boxes": result["boxes"],
            "labels": result["labels"],
            "alerts": result["alerts"],
        })
    except Exception as e:
        emit("error", {"message": str(e)})


@socketio.on("start_video")
def handle_start_video(data):
    """视频检测：后端逐帧处理，推送给前端"""
    video_path = data.get("video_path")
    scene = data.get("scene")
    if not video_path or not Path(video_path).exists():
        emit("error", {"message": "Video file not found"})
        return

    if scene and scene != detector.current_scene:
        detector.load_scene(scene)

    detector.reset_rules()
    video_stop_flag.clear()

    def process_video():
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_interval = 1.0 / fps
        last_emit_time = 0

        while cap.isOpened() and not video_stop_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            result = detector.detect_frame_full(frame)
            _, buffer = cv2.imencode(".jpg", result["annotated_frame"])
            img_base64 = base64.b64encode(buffer).decode("utf-8")

            # 控制发送频率，避免前端卡顿
            now = time.time()
            if now - last_emit_time >= 0.05:  # 最�?20fps
                socketio.emit("video_frame", {
                    "frame": f"data:image/jpeg;base64,{img_base64}",
                    "labels": result["labels"],
                    "alerts": result["alerts"],
                })
                last_emit_time = now

            time.sleep(max(0, frame_interval - 0.03))

        cap.release()
        socketio.emit("video_ended", {})

        # 清理临时文件
        try:
            Path(video_path).unlink(missing_ok=True)
        except Exception:
            pass

    threading.Thread(target=process_video, daemon=True).start()


@socketio.on("stop_detection")
def handle_stop_detection():
    video_stop_flag.set()
    detector.reset_rules()
    emit("stopped", {})


if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000, debug=False)
