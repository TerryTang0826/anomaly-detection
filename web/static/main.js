const socket = io();
const canvas = document.getElementById('mainCanvas');
const ctx = canvas.getContext('2d');
const video = document.getElementById('cameraVideo');

let currentMode = null;      // 'camera' | 'video' | 'image' | null
let cameraStream = null;
let frameInterval = null;
let isProcessing = false;
let pendingFrameData = null;

// ========== 初始化 ==========
window.addEventListener('DOMContentLoaded', () => {
    loadScenes();
    resetDisplay();
});

// ========== 场景管理 ==========
async function loadScenes() {
    try {
        const res = await fetch('/api/scenes');
        const data = await res.json();
        const select = document.getElementById('sceneSelect');
        select.innerHTML = '';
        data.scenes.forEach(s => {
            const opt = document.createElement('option');
            opt.value = s;
            opt.textContent = s;
            if (s === data.current_scene) opt.selected = true;
            select.appendChild(opt);
        });
    } catch (e) {
        console.error('加载场景失败:', e);
    }
}

document.getElementById('sceneSelect').addEventListener('change', async (e) => {
    try {
        await fetch('/api/scene', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ scene: e.target.value })
        });
        resetDisplay();
    } catch (e) {
        console.error('切换场景失败:', e);
    }
});

// ========== SocketIO 事件 ==========
socket.on('frame_result', (data) => {
    if (currentMode === 'camera' && pendingFrameData) {
        const img = new Image();
        img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;
            ctx.drawImage(img, 0, 0);
            drawBoxes(data.boxes);
            updateStatus(data.labels, data.alerts, true);
            pendingFrameData = null;
            isProcessing = false;
        };
        img.src = pendingFrameData;
    }
});

socket.on('video_frame', (data) => {
    if (currentMode === 'video') {
        drawImage(data.frame);
        updateStatus(data.labels, data.alerts, true);
    }
});

socket.on('video_ended', () => {
    currentMode = null;
    resetDisplay();
});

socket.on('stopped', () => {
    currentMode = null;
    resetDisplay();
});

socket.on('error', (data) => {
    console.error('Socket 错误:', data.message);
    alert('错误: ' + data.message);
    isProcessing = false;
});

// ========== 摄像头模式 ==========
document.getElementById('btnCamera').addEventListener('click', async () => {
    stopAll();
    currentMode = 'camera';

    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
        video.srcObject = cameraStream;
        await video.play();

        // 显示提示文字
        resetDisplay();
        ctx.fillStyle = '#333';
        ctx.font = '16px Microsoft YaHei';
        ctx.textAlign = 'center';
        ctx.fillText('摄像头已开启，正在初始化...', canvas.width / 2, canvas.height / 2);

        // 等待视频尺寸就绪
        await new Promise(resolve => {
            const check = () => {
                if (video.videoWidth > 0) resolve();
                else setTimeout(check, 50);
            };
            check();
        });

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        // 每 200ms 发送一帧
        frameInterval = setInterval(() => {
            if (!isProcessing) sendCameraFrame();
        }, 200);
    } catch (err) {
        alert('无法打开摄像头: ' + err.message);
        currentMode = null;
    }
});

function sendCameraFrame() {
    if (!video.videoWidth || isProcessing) return;
    isProcessing = true;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    pendingFrameData = canvas.toDataURL('image/jpeg', 0.75);

    const scene = document.getElementById('sceneSelect').value;
    socket.emit('detect_frame', { frame: pendingFrameData, scene });
}

// ========== 视频模式 ==========
document.getElementById('btnVideo').addEventListener('click', () => {
    document.getElementById('fileVideo').click();
});

document.getElementById('fileVideo').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopAll();
    currentMode = 'video';
    e.target.value = ''; // 允许重复选同一文件

    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#333';
    ctx.font = '16px Microsoft YaHei';
    ctx.textAlign = 'center';
    ctx.fillText('正在上传视频...', canvas.width / 2, canvas.height / 2);

    try {
        const formData = new FormData();
        formData.append('file', file);
        const res = await fetch('/api/upload_video', { method: 'POST', body: formData });
        const data = await res.json();

        if (data.success) {
            const scene = document.getElementById('sceneSelect').value;
            socket.emit('start_video', { video_path: data.video_path, scene });
        } else {
            alert('视频上传失败: ' + (data.error || '未知错误'));
            currentMode = null;
            resetDisplay();
        }
    } catch (err) {
        alert('视频上传出错: ' + err.message);
        currentMode = null;
        resetDisplay();
    }
});

// ========== 图片模式 ==========
document.getElementById('btnImage').addEventListener('click', () => {
    document.getElementById('fileImage').click();
});

document.getElementById('fileImage').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    stopAll();
    currentMode = 'image';
    e.target.value = '';

    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#333';
    ctx.font = '16px Microsoft YaHei';
    ctx.textAlign = 'center';
    ctx.fillText('正在检测图片...', canvas.width / 2, canvas.height / 2);

    try {
        const formData = new FormData();
        formData.append('file', file);
        formData.append('scene', document.getElementById('sceneSelect').value);

        const res = await fetch('/api/detect_image', { method: 'POST', body: formData });
        const data = await res.json();

        if (data.image) {
            drawImage(data.image);
            updateStatus(data.labels, data.alerts, false);
        } else {
            alert('检测失败: ' + (data.error || '未知错误'));
            resetDisplay();
        }
    } catch (err) {
        alert('图片检测出错: ' + err.message);
        resetDisplay();
    }
    currentMode = null;
});

// ========== 停止 ==========
document.getElementById('btnStop').addEventListener('click', () => {
    stopAll();
    socket.emit('stop_detection');
});

function stopAll() {
    if (cameraStream) {
        cameraStream.getTracks().forEach(t => t.stop());
        cameraStream = null;
    }
    if (frameInterval) {
        clearInterval(frameInterval);
        frameInterval = null;
    }
    video.srcObject = null;
    pendingFrameData = null;
    isProcessing = false;
    currentMode = null;
}

// ========== 显示辅助 ==========
function resetDisplay() {
    canvas.width = 800;
    canvas.height = 520;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#888888';
    ctx.font = '18px Microsoft YaHei';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('等待选择场景与输入...', canvas.width / 2, canvas.height / 2);
    ctx.textBaseline = 'alphabetic';

    document.getElementById('statusText').textContent = '无';
    document.getElementById('alertText').textContent = '无';
}

function drawBoxes(boxes) {
    if (!boxes || boxes.length === 0) return;

    boxes.forEach(b => {
        const w = b.x2 - b.x1;
        const h = b.y2 - b.y1;

        // 框
        ctx.strokeStyle = '#00ff00';
        ctx.lineWidth = 2;
        ctx.strokeRect(b.x1, b.y1, w, h);

        // 标签背景
        const text = `${b.label} ${b.conf}`;
        ctx.font = 'bold 14px Microsoft YaHei';
        const metrics = ctx.measureText(text);
        const tw = metrics.width;
        const th = 18;

        ctx.fillStyle = 'rgba(0, 255, 0, 0.8)';
        ctx.fillRect(b.x1, b.y1 - th, tw + 6, th);

        // 标签文字
        ctx.fillStyle = '#000000';
        ctx.fillText(text, b.x1 + 3, b.y1 - 4);
    });
}

function drawImage(imageSrc) {
    const img = new Image();
    img.onload = () => {
        canvas.width = img.width;
        canvas.height = img.height;
        ctx.drawImage(img, 0, 0);
    };
    img.onerror = () => {
        console.error('图片加载失败');
    };
    img.src = imageSrc;
}

function updateStatus(labels, alerts, isVideo) {
    // 统计标签
    const counts = {};
    (labels || []).forEach(l => {
        counts[l] = (counts[l] || 0) + 1;
    });
    const summary = Object.entries(counts)
        .sort((a, b) => a[0].localeCompare(b[0]))
        .map(([label, count]) => `${label} x${count}`)
        .join('，') || '无';
    document.getElementById('statusText').textContent = summary;

    // 告警
    if (!alerts || alerts.length === 0) {
        document.getElementById('alertText').textContent = '无';
        return;
    }

    const alertTexts = alerts.map(a => {
        const name = a.display_name || a.name;
        if (isVideo) {
            const active = (a.active_seconds || 0).toFixed(1);
            const trigger = (a.trigger_seconds || 0).toFixed(1);
            return `${name} (${active}s/${trigger}s)`;
        }
        return name;
    });
    document.getElementById('alertText').textContent = alertTexts.join('；');
}
