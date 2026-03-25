"""
AIMemoryShare 推理服务端
通过共享内存接收图像数据，执行 YOLO 推理，返回结果。

启动方式（通常由宿主程序自动启动）：
    python ai_server.py --shm_name aimemoryshare_detect_12345 --model_path model.pt --model_type detect --device 0 --parent_pid 12345
"""

import sys
import os
import json
import signal
import logging
import argparse
import atexit
import traceback
import time

# 添加脚本所在目录到 sys.path，以便导入同目录下的本地模块
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

from shared_memory_handler import SharedMemoryHandler, CMD_EXIT, CMD_INFERENCE_REQUEST
from inference_engine import YoloInferenceEngine, MODEL_TYPE_DETECT
from model_manager import ModelHandler, DeviceDetector

# 日志配置：输出到 stdout，供 C# 端捕获
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# 模型类型名称到整数的映射
MODEL_TYPE_MAP = {
    "detect": 0,
    "segment": 1,
    "obb": 2,
    "classify": 3,
}

# 全局引用，用于 cleanup
_shm_handler: SharedMemoryHandler | None = None
_running = True
_parent_pid: int | None = None
_last_parent_check_time: float = time.time()


def is_parent_process_alive(parent_pid: int | None) -> bool:
    """
    检测宿主进程是否还活着
    
    Args:
        parent_pid: 父进程 ID（如果为 None 则跳过检测）
    
    Returns:
        True 表示父进程存活或未指定检测，False 表示父进程已退出
    """
    if parent_pid is None:
        return True
    
    # 尝试使用 psutil（如果可用）
    try:
        import psutil
        try:
            process = psutil.Process(parent_pid)
            is_alive = process.is_running()
            logger.debug(f"父进程状态检查（psutil）: PID={parent_pid}, 存活={is_alive}")
            return is_alive
        except psutil.NoSuchProcess:
            logger.warning(f"父进程 PID={parent_pid} 不存在")
            return False
        except Exception as e:
            logger.warning(f"psutil 检查父进程异常: {e}")
            return True  # 异常时假设父进程存活，避免误触发
    except ImportError:
        pass
    
    # 之后再尝试使用 Windows API（通过 ctypes）
    if sys.platform == "win32":
        try:
            import ctypes
            # Windows API: OpenProcess 返回 0 表示进程不存在
            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_INFORMATION = 0x0400
            handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION, False, parent_pid)
            
            if handle == 0:
                logger.warning(f"父进程 PID={parent_pid} 已退出（OpenProcess 失败）")
                return False
            
            # 调用 GetExitCodeProcess 检查进程是否存活
            exit_code = ctypes.c_ulong()
            still_active = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            kernel32.CloseHandle(handle)
            
            # still_active == 0 表示检查失败，STILL_ACTIVE = 259
            STILL_ACTIVE = 259
            is_alive = (still_active != 0) and (exit_code.value == STILL_ACTIVE)
            logger.debug(f"父进程状态检查（Windows API）: PID={parent_pid}, 存活={is_alive}")
            return is_alive
        except Exception as e:
            logger.warning(f"Windows API 检查父进程异常: {e}")
            return True  # 异常时假设父进程存活
    
    # 非 Windows 或两种方式都失败，假设父进程存活
    return True


def cleanup():
    """退出时清理资源"""
    global _shm_handler
    if _shm_handler is not None:
        try:
            _shm_handler.close()
        except Exception:
            pass
        _shm_handler = None
    logger.info("AI 推理服务已停止")


def signal_handler(signum, frame):
    """信号处理：优雅退出"""
    global _running
    logger.info(f"收到信号 {signum}，准备退出...")
    _running = False


def detect_device():
    """
    自动检测是否可以使用GPU
    如果CUDA可用，返回GPU设备ID；否则返回-1表示使用CPU
    """
    return DeviceDetector.get_gpu_device_id()


def parse_args():
    parser = argparse.ArgumentParser(description="AIMemoryShare 推理服务")
    parser.add_argument("--shm_name", required=True, help="共享内存名称")
    parser.add_argument("--model_path", required=True, help="模型文件路径")
    parser.add_argument("--model_type", default="detect", help="模型类型: detect/segment/obb/classify")
    parser.add_argument("--parent_pid", type=int, default=None, help="父进程 ID（宿主进程 PID，用于检测进程存活）")
    return parser.parse_args()


def warmup_model(model_handler: 'ModelHandler', model_type: int):
    """
    模型预热：使用虚拟数据进行推理，触发 JIT 编译、显存分配等初始化步骤
    避免第一次实际推理速度过慢
    """
    import numpy as np
    
    try:
        logger.info("开始模型预热...")
        
        # 使用常见的推理尺寸进行预热（YOLO 常用 640x640）
        warmup_sizes = [(640, 640), (416, 416)]
        
        for height, width in warmup_sizes:
            # 创建虚拟灰度图像（随机噪声）
            dummy_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            
            # 执行推理（结果将被丢弃）
            _ = model_handler.predict(
                dummy_image,
                confidence=0.5,
                iou=0.45,
                model_type=model_type
            )
            logger.info(f"  预热: {width}x{height} 完成")
        
        logger.info("模型预热完成")
    except Exception as e:
        # 预热失败不应该导致进程退出，只记录警告
        logger.warning(f"模型预热失败（非致命）: {e}")


def main():
    global _shm_handler, _running, _parent_pid, _last_parent_check_time

    args = parse_args()
    _parent_pid = args.parent_pid  # 保存父进程 ID
    model_type_int = MODEL_TYPE_MAP.get(args.model_type, MODEL_TYPE_DETECT)
    
    # 自动检测GPU是否可用
    device =  detect_device()

    logger.info(f"AIMemoryShare 推理服务启动")
    logger.info(f"  共享内存: {args.shm_name}")
    logger.info(f"  模型路径: {args.model_path}")
    logger.info(f"  模型类型: {args.model_type} ({model_type_int})")
    logger.info(f"  设备: {'CPU' if device < 0 else f'CUDA:{device}'}")
    if _parent_pid is not None:
        logger.info(f"  父进程 PID: {_parent_pid}")
    
    # 输出设备检测信息
    device_info = DeviceDetector.get_device_info()
    logger.info(f"设备能力:")
    logger.info(f"  GPU 可用: {device_info['gpu_available']}")
 

    # 注册清理和信号
    atexit.register(cleanup)
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 加载模型（使用新的 ModelHandler）
    model_handler = ModelHandler()
    try:
        backend, engine = model_handler.load_model(args.model_path, model_type_int, device)
        logger.info(f"模型加载成功，使用推理后端: {backend}")
    except Exception as e:
        logger.error(f"模型加载失败: {e}")
        sys.exit(1)

    # 模型预热：避免第一次推理速度过慢
    warmup_model(model_handler, model_type_int)

    # 连接共享内存
    _shm_handler = SharedMemoryHandler(args.shm_name)
    try:
        _shm_handler.connect()
    except Exception as e:
        logger.error(f"共享内存连接失败: {e}")
        sys.exit(2)

    logger.info("推理服务就绪，等待请求...")
    # 设置初始化状态标志为 "完成"（2），C# 端通过轮询此标志位用极低开销检测初始化完成
    _shm_handler.set_initialization_state(2)
    sys.stdout.flush()       
    
    # 主循环
    while _running:
        try:
            # 定期检测父进程存活状态（每 5 秒检查一次）
            current_time = time.time()
            if current_time - _last_parent_check_time >= 5.0:
                _last_parent_check_time = current_time
                if not is_parent_process_alive(_parent_pid):
                    logger.warning(f"父进程不存活，准备退出...")
                    break
            
            # 等待请求信号（5 秒超时，用于检查退出标志）
            if not _shm_handler.wait_request(timeout_ms=5000):
                continue

            # 读取 Header
            header = _shm_handler.read_header()
            command = header["command"]

            # 检查退出指令
            if command == CMD_EXIT:
                logger.info("收到退出指令")
                break

            # 非推理请求则忽略
            if command != CMD_INFERENCE_REQUEST:
                continue
            
            # 读取图像
            image = _shm_handler.read_image(header)
            conf = header["confidence_threshold"]
            iou = header["iou_threshold"]
            mt = header["model_type"]

            logger.info(
                f"推理请求: {header['image_width']}x{header['image_height']}x{header['image_channels']}, "
                f"conf={conf:.2f}, iou={iou:.2f}"
            )

            # 执行推理
            result = model_handler.predict(image, confidence=conf, iou=iou, model_type=mt)

            # 写入结果
            result_json = json.dumps(result, ensure_ascii=False)
            result_bytes = result_json.encode("utf-8")
            _shm_handler.write_result(result_bytes)

            logger.info(
                f"推理完成: {result['detection_count']} 个检测, "
                f"推理 {result['inference_time_ms']:.1f}ms + 后处理 {result.get('postprocess_time_ms', 0):.1f}ms "
                f"(总耗时 {result['inference_time_ms'] + result.get('postprocess_time_ms', 0):.1f}ms)"
            )

            # 发送响应信号
            _shm_handler.signal_response()

        except Exception as e:
            logger.error(f"推理循环异常: {e}")
            logger.error(traceback.format_exc())

            # 尝试写回错误
            try:
                if _shm_handler is not None:
                    _shm_handler.write_error(100, str(e))
                    _shm_handler.signal_response()
            except Exception:
                pass

    cleanup()


if __name__ == "__main__":
    main()
