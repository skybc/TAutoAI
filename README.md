# AIMemoryShare

`AIMemoryShare` 是一个独立的 **AGPL-3.0** Python 仓库，用于承载基于 YOLO 的推理与训练脚本。
它面向通过 **共享内存 + 子进程** 方式接入 Python 能力的宿主程序，便于将 Python 侧源码、依赖与运行时环境独立部署。

当前仓库包含两部分内容：

- `AIMemoryShare.Inference`：YOLO 推理服务端脚本
- `AIMemoryShare.Training`：YOLO 训练脚本与训练进度输出协议

## 目录结构

```text
AIMemoryShare/
├── LICENSE.txt
├── README.md
├── AIMemoryShare.Inference/
│   └── Scripts/
│       ├── ai_server.py
│       ├── inference_engine.py
│       ├── model_manager.py
│       ├── shared_memory_handler.py
│       ├── requirements.txt
│       └── test.py
└── AIMemoryShare.Training/
	└── Scripts/
		└── train_yolo.py
```

## 部署约定

推荐部署方式：

1. 将仓库部署到 `C:\AIMemoryShare`
2. 通过环境变量 `AIMEMORYSHARE_ROOT` 指向实际根目录（如需自定义）
3. 准备好对应 Python 环境，例如：
   - `C:\AIMemoryShare\python.exe`
   - `C:\AIMemoryShare\Scripts\python.exe`

推理脚本默认路径：`AIMemoryShare.Inference/Scripts/ai_server.py`

训练脚本默认路径：`AIMemoryShare.Training/Scripts/train_yolo.py`

## Python 依赖

推理端最小依赖见 `AIMemoryShare.Inference/Scripts/requirements.txt`。

安装示例：

- `pip install -r AIMemoryShare.Inference/Scripts/requirements.txt`

训练脚本还需要安装：

- `ultralytics`
- `torch`
- 对应 CUDA 或 CPU 运行时

## 集成说明

宿主程序通常需要负责以下工作：

- 创建共享内存与同步事件
- 启动、监控和关闭 Python 子进程
- 传入模型路径、数据路径与运行参数
- 解析训练进度 JSON 和推理结果 JSON

训练脚本通过 stdout 输出结构化 JSON，当前前缀为 `##AIMEMORYSHARE##`。

## 许可证

本仓库按 **AGPL-3.0** 发布，仅包含 Python 侧源码与相关依赖约定。