# 园区异常行为识别系统（YOLOv8 + PyQt5 / Web）

基于 YOLOv8 的分场景目标检测与异常行为识别系统，支持桌面端（PyQt5）和网页端（Flask）两种运行方式。

## 技术栈

- **目标检测**：YOLOv8（Ultralytics）
- **桌面 GUI**：PyQt5
- **Web 后端**：Flask + Flask-SocketIO
- **Web 前端**：原生 HTML5 + Canvas + Socket.IO
- **规则引擎**：自定义时间窗口规则系统（支持 `all`/`any`/`count_compare`）

## 功能特性

- **多场景切换**：水域（钓鱼/游泳检测）、林地（火灾/烟雾/钓鱼/游泳）、工地（安全帽佩戴/火灾）
- **三种输入方式**：摄像头实时识别、本地视频识别、本地图片识别
- **智能告警规则**：基于时间窗口的异常行为判定，支持冷却时间防止重复告警
- **实时画框与告警叠加**：检测框 + 告警文字直接绘制在画面上

## 目录结构

```
├── code/                   # 桌面端程序
│   ├── yolo_gui4.py       # PyQt5 主程序（推荐入口）
│   ├── train.py           # YOLOv8 训练脚本
│   └── config.yaml        # 场景与规则配置
├── web/                    # 网页端程序
│   ├── app.py             # Flask + SocketIO 后端
│   ├── detector.py        # 核心检测模块（复用桌面版规则引擎）
│   ├── config.yaml        # 配置文件
│   ├── templates/
│   │   └── index.html     # 前端页面
│   └── static/
│       ├── style.css      # 页面样式
│       └── main.js        # 前端交互逻辑
├── datasets/              # 数据集（YOLOv8 格式）
├── models/                # 训练好的模型权重
├── 测试/                   # 测试用图片
├── requirements.txt       # Python 依赖
└── README.md
```

## 环境安装

```bash
# 1. 创建虚拟环境
python -m venv env

# 2. 激活虚拟环境（Windows PowerShell）
env\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt
```

> 首次安装依赖需要下载 PyTorch，耗时约 5~10 分钟，请耐心等待。

## 运行方式

### 方式一：桌面端（PyQt5）

```bash
cd code
python yolo_gui4.py
```

### 方式二：网页端（Flask）

```bash
cd web
python app.py
```

浏览器访问：**http://localhost:5000**

## 配置说明（config.yaml）

场景配置示例：

```yaml
scenes:
  水域:
    model_path: "models/water/weights/best.pt"
    class_names:
      0: rod
      1: swimmer
      2: person
    rules:
      - name: fishing_detected
        display_name: "疑似钓鱼"
        type: all
        labels: ["person", "rod"]
        window_seconds: 10
        trigger_seconds: 3
        cooldown_seconds: 30
```

规则类型：
- `all`：指定标签**全部出现**时触发
- `any`：指定标签**任一出现**时触发
- `count_compare`：两个标签数量满足比较关系时触发（如 `helmet < human`）

## 常见问题

**Q: 启动时提示 `config.yaml not found`？**  
A: 确保在 `code/` 或 `web/` 目录下运行程序。

**Q: 网页版摄像头无法打开？**  
A: 浏览器需要 HTTPS 或 `localhost` 环境才能调用摄像头。本地运行时请使用 `http://localhost:5000` 访问。

**Q: 网页版视频检测卡顿？**  
A: 视频处理依赖服务器算力，首次加载模型需要几秒时间。
