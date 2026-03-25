"""
模型管理器
统一管理模型加载、转换、推理引擎选择

包含以下核心功能：
1. GPU/TensorRT 检测
2. 模型格式转换 (PT -> ONNX)
3. ONNX/TensorRT 推理引擎支持
4. 推理引擎选择策略
"""

import os
import logging
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from enum import Enum

logger = logging.getLogger(__name__)


class InferenceBackend(Enum):
    """推理后端类型"""
    PT = "pt"           # PyTorch (ultralytics)
    ONNX = "onnx"       # ONNX 推理
    TENSORRT = "tensorrt"  # TensorRT 推理


class DeviceDetector:
    """检测设备能力，包括GPU和TensorRT"""

    @staticmethod
    def has_cuda() -> bool:
        """检查是否有CUDA GPU"""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception as e:
            logger.warning(f"检查 CUDA 失败: {e}")
            return False

    @staticmethod
    def get_gpu_device_id() -> int:
        """获取第一个可用的GPU ID，若无GPU返回-1"""
        if DeviceDetector.has_cuda():
            return 0
        return -1

    @staticmethod
    def has_tensorrt() -> bool:
        """检查是否有 TensorRT"""
        try:
            import tensorrt
            logger.info(f"检测到 TensorRT {tensorrt.__version__}")
            return True
        except ImportError:
            logger.info("TensorRT 未安装")
            return False
        except Exception as e:
            logger.warning(f"检查 TensorRT 失败: {e}")
            return False

    @staticmethod
    def get_device_info() -> dict:
        """获取完整的设备信息"""
        gpu_available = DeviceDetector.has_cuda()
        tensorrt_available = DeviceDetector.has_tensorrt()
        
        return {
            "gpu_available": gpu_available,
            "gpu_device_id": 0 if gpu_available else -1,
            "tensorrt_available": tensorrt_available and gpu_available,
        }


class ModelConverter:
    """模型格式转换工具"""

    @staticmethod
    def pt_to_onnx(pt_path: str, onnx_path: str, model_type: str = "detect") -> bool:
        """
        将 PyTorch 模型转换为 ONNX 格式

        Args:
            pt_path: PT 模型文件路径
            onnx_path: 输出 ONNX 文件路径
            model_type: 模型类型 (detect/segment/obb/classify)

        Returns:
            转换是否成功
        """
        try:
            from ultralytics import YOLO
            
            logger.info(f"开始转换模型: {pt_path} -> {onnx_path}")
            
            # 加载 PT 模型
            model = YOLO(pt_path, task=model_type)
            
            # 导出为 ONNX
            model.export(format="onnx", imgsz=640, device=0, half=False, dynamic=False)
            
            logger.info(f"模型转换成功: {onnx_path}")
            return True
            
        except Exception as e:
            logger.error(f"模型转换失败: {e}")
            return False

    @staticmethod
    def has_matching_onnx(pt_path: str) -> Tuple[bool, Optional[str]]:
        """
        检查是否存在同名(但拓展名为.onnx)的ONNX模型文件

        Args:
            pt_path: PT 模型文件路径

        Returns:
            (是否存在同名ONNX文件, ONNX文件路径)
        """
        pt_path = Path(pt_path)
        onnx_path = pt_path.with_suffix(".onnx")
        
        if onnx_path.exists():
            logger.info(f"检测到同名 ONNX 文件: {onnx_path}")
            return True, str(onnx_path)
        
        logger.info(f"未找到同名 ONNX 文件: {onnx_path}")
        return False, None


class ModelHandler:
    """
    统一的模型处理器
    负责模型加载、格式选择、推理引擎创建
    """

    def __init__(self):
        self._model = None
        self._backend = None
        self._model_path = None
        self._model_type = None

    def load_model(
        self,
        pt_path: str,
        model_type: int,
        device: int = 0,
    ) -> Tuple[str, object]:
        """
        智能加载模型，选择最优推理引擎

        策略：
        1. 如果 GPU 不可用或设备为 CPU -> 使用 PT 推理
        2. 如果 GPU 可用且 TensorRT 可用:
           - 检查是否有同名 ONNX 文件，若没有则转换
           - 返回 ONNX/TensorRT 推理引擎
        3. 如果仅 GPU 可用但无 TensorRT -> 使用 PT GPU 推理

        Args:
            pt_path: PT 模型文件路径
            model_type: 模型类型
            device: GPU 设备 ID (-1 为 CPU)

        Returns:
            (选择的推理后端, 推理引擎实例)
        """
        from inference_engine import YoloInferenceEngine
        
        logger.info(f"开始加载模型: {pt_path}")
        logger.info(f"模型类型: {model_type}, 设备: {device}")

        # 检测设备能力
        device_info = DeviceDetector.get_device_info()
        logger.info(f"设备信息: {device_info}")

        self._model_path = pt_path
        self._model_type = model_type

       
        logger.info("使用 PyTorch (GPU) 推理")
        self._backend = InferenceBackend.PT
        engine = YoloInferenceEngine()
        engine.load_model(pt_path, model_type, device)
        self._model = engine
        return InferenceBackend.PT.value, engine
 
 
    def predict(self, image: np.ndarray, confidence: float = 0.3, iou: float = 0.45, model_type: int = None) -> dict:
        """
        执行推理

        Args:
            image: 输入图像
            confidence: 置信度阈值
            iou: IOU 阈值
            model_type: 模型类型

        Returns:
            推理结果
        """
        if self._model is None:
            raise RuntimeError("模型未加载")
        
        return self._model.predict(image, confidence=confidence, iou=iou, model_type=model_type)

    def get_backend(self) -> str:
        """获取当前使用的推理后端"""
        return self._backend.value if self._backend else "unknown"


def model_type_to_str(model_type: int) -> str:
    """将模型类型整数转换为字符串"""
    MODEL_TYPE_NAMES = {
        0: "detect",
        1: "segment",
        2: "obb",
        3: "classify",
    }
    return MODEL_TYPE_NAMES.get(model_type, "detect")
