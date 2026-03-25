"""
YOLO 推理引擎封装
统一封装 ultralytics YOLO 的检测、分割、OBB、分类推理，输出标准 JSON 格式。
"""

import json
import time
import logging
import numpy as np
import cv2  

logger = logging.getLogger(__name__)

# 模型类型常量
MODEL_TYPE_DETECT = 0
MODEL_TYPE_SEGMENT = 1
MODEL_TYPE_OBB = 2
MODEL_TYPE_CLASSIFY = 3

MODEL_TYPE_NAMES = {
    MODEL_TYPE_DETECT: "detect",
    MODEL_TYPE_SEGMENT: "segment",
    MODEL_TYPE_OBB: "obb",
    MODEL_TYPE_CLASSIFY: "classify",
}


class YoloInferenceEngine:
    """YOLO 推理引擎，封装 ultralytics 库"""

    def __init__(self):
        self._model = None
        self._model_path: str = ""
        self._model_type: int = MODEL_TYPE_DETECT

    def load_model(self, model_path: str, model_type: int, device: int = 0):
        """
        加载 YOLO 模型

        Args:
            model_path: 模型文件路径（.pt 或 .onnx）
            model_type: 模型类型
            device: GPU 设备 ID
        """
        from ultralytics import YOLO

        self._model_path = model_path
        self._model_type = model_type
        self._device = device
        # 根据模型类型配置 task
        task_map = {
            MODEL_TYPE_DETECT: "detect",
            MODEL_TYPE_SEGMENT: "segment",
            MODEL_TYPE_OBB: "obb",
            MODEL_TYPE_CLASSIFY: "classify",
        }
        task = task_map.get(model_type, "detect")

        logger.info(f"加载模型: {model_path}, 类型: {task}, 设备: {device}")
        # model 是否".engine"
        # 尝试加载 TensorRT 引擎，如果失败则回退到 pt
        self._isTensorRT = False
        if(self._device<0):
            logger.info("CPU 模式不使用 TensorRT")
            model_path = model_path.replace(".engine",".pt")
        if(model_path.endswith(".engine")):
            try:
                self._model = YOLO(model_path, task=task)
                self._isTensorRT = True
            except Exception as e:
                print(f"加载 TensorRT 引擎失败: {e},加载.pt")
                model_path = model_path.replace(".engine",".pt")
                self._model = YOLO(model_path, task=task)
        else:
            self._model = YOLO(model_path, task=task)
        
        if(not self._isTensorRT):            
            # 设置设备
            if device >= 0:
                self._device = f"cuda:{device}"
                try:
                    self._model.model = self._model.model.half().to('cuda')  # FP16量化
                except Exception as e:
                    logger.warning(f"FP16 量化失败，使用原始精度: {e}")
            else:
                self._device = "cpu"
        
        if device >= 0:
            # 尝试预热模型
            try:
                dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
                self._model.predict(source=dummy_input, device=self._device, verbose=False,batch=1)
                logger.info("模型预热完成")
            except Exception as e:
                logger.warning(f"模型预热失败: {e}")

        logger.info(f"模型加载完成: {model_path}")

    def predict(
        self,
        image: np.ndarray,
        confidence: float = 0.3,
        iou: float = 0.45,
        model_type: int | None = None,
    ) -> dict:
        """
        执行推理

        Args:
            image: 输入图像 (H, W, C) BGR 或 (H, W) 灰度
            confidence: 置信度阈值
            iou: IOU 阈值
            model_type: 模型类型（None 时使用加载时的类型）

        Returns:
            标准格式的结果字典
        """
        if self._model is None:
            raise RuntimeError("模型未加载")

        mt = model_type if model_type is not None else self._model_type
        start_time = time.perf_counter()

        results = self._model.predict(
            source=image,
            conf=confidence,
            iou=iou,
            device=self._device,
            batch=1,
            verbose=False,
        )

        inference_ms = (time.perf_counter() - start_time) * 1000.0
        postprocess_start = time.perf_counter()

        if not results or len(results) == 0:
            return self._empty_result(mt, image.shape, inference_ms, 0)

        result = results[0]  # 单张图像

        if mt == MODEL_TYPE_DETECT:
            result_dict = self._parse_detection(result, image.shape, inference_ms)
        elif mt == MODEL_TYPE_SEGMENT:
            result_dict = self._parse_segmentation(result, image.shape, inference_ms)
        elif mt == MODEL_TYPE_OBB:
            result_dict = self._parse_obb(result, image.shape, inference_ms)
        elif mt == MODEL_TYPE_CLASSIFY:
            result_dict = self._parse_classification(result, image.shape, inference_ms)
        else:
            result_dict = self._parse_detection(result, image.shape, inference_ms)
        
        # 计算后处理耗时
        postprocess_ms = (time.perf_counter() - postprocess_start) * 1000.0
        result_dict["postprocess_time_ms"] = round(postprocess_ms, 2)
        logger.info(f"推理耗时: {inference_ms:.2f}ms, 后处理耗时: {postprocess_ms:.2f}ms")
        
        return result_dict

    def _empty_result(self, model_type: int, shape: tuple, inference_ms: float, postprocess_ms: float = 0) -> dict:
        h, w = shape[:2]
        return {
            "model_type": MODEL_TYPE_NAMES.get(model_type, "detect"),
            "detections": [],
            "detection_count": 0,
            "inference_time_ms": round(inference_ms, 2),
            "postprocess_time_ms": round(postprocess_ms, 2),
            "image_width": w,
            "image_height": h,
            "error_code": 0,
            "error_message": None,
        }

    def _parse_detection(self, result, shape: tuple, inference_ms: float) -> dict:
        """解析目标检测结果"""
        h, w = shape[:2]
        detections = []

        if result.boxes is not None:
            boxes = result.boxes
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                cls_name = result.names.get(cls_id, str(cls_id))

                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "x": round(float(x1), 2),
                    "y": round(float(y1), 2),
                    "width": round(float(x2 - x1), 2),
                    "height": round(float(y2 - y1), 2),
                })

        return {
            "model_type": "detect",
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": round(inference_ms, 2),
            "image_width": w,
            "image_height": h,
            "error_code": 0,
            "error_message": None,
        }

    def _mask_to_polygon(self, mask, orig_shape):
        """
        将 mask 转换为多边形轮廓点。

        支持 GPU 加速：如果输入是 PyTorch GPU 张量，在 GPU 上进行 resize/threshold/面积检查，
        仅轮廓提取时转 CPU，避免频繁的 GPU↔CPU 数据拷贝。

        正确处理 TensorRT 模型输出的 mask 带 letterbox padding 的情况：
        YOLO 预处理将原图缩放并居中 padding 到正方形（如 640x640），
        TRT 输出的 mask 可能仍在该 letterboxed 空间中，需先裁剪去除 padding 再 resize 到原图尺寸。
        """
        h, w = orig_shape  # 目标原图尺寸 (H, W)
        
        # 判断输入是否为 PyTorch 张量（GPU 推理的情况）
        is_torch_tensor = False
        is_gpu_tensor = False
        try:
            import torch
            if isinstance(mask, torch.Tensor):
                is_torch_tensor = True
                is_gpu_tensor = mask.is_cuda
        except ImportError:
            pass
        
        # 如果是 GPU 张量，在 GPU 上进行初步处理
        if is_torch_tensor and is_gpu_tensor:
            return self._mask_to_polygon_gpu(mask, orig_shape)
        
        # 否则使用 CPU 路径（numpy 或转换后的 numpy）
        if is_torch_tensor:
            mask = mask.cpu().numpy()
        
        mh, mw = mask.shape[:2]  # 当前 mask 尺寸

        if mh != h or mw != w:
            # 计算 letterbox 缩放比例（YOLO 预处理使用 min-scale + 居中 padding）
            scale = min(mh / h, mw / w)
            scaled_h = int(round(h * scale))
            scaled_w = int(round(w * scale))
            # 居中 padding 的偏移量
            pad_top = (mh - scaled_h) // 2
            pad_left = (mw - scaled_w) // 2
            # 裁剪去除 letterbox padding，保留有效内容区域
            mask = mask[pad_top: pad_top + scaled_h, pad_left: pad_left + scaled_w]
            # resize 到原图尺寸，使用最快的最近邻插值
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        # 快速二值化（概率 > 0.5 为前景）
        mask_binary = (mask > 0.5).astype(np.uint8)
        
        # 快速检查前景面积是否合理（避免处理过小或异常的mask）
        foreground_pixels = cv2.countNonZero(mask_binary)
        total_pixels = h * w
        
        # 如果前景面积小于1像素或大于99%，认为无效
        if foreground_pixels < 1 or foreground_pixels > int(0.99 * total_pixels):
            return None
        
        # 仅当前景面积在合理范围内时，才进行连通域分析以确保轮廓单一性
        # 大多数情况下 YOLO 分割已足够干净，这一步可以加快处理
        if foreground_pixels > total_pixels * 0.05:  # 前景 > 5% 时做连通域分析
            # 连通域分析，取最大连通域（确保单一连续缺陷）
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_binary)
            if num_labels <= 1:
                mask_binary = mask_binary  # 只有背景，直接用原mask
            else:
                # 取最大连通域
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                mask_binary = (labels == largest).astype(np.uint8)

        # 提取外轮廓（使用CHAIN_APPROX_SIMPLE节省点数和后续处理开销）
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)
        points = contour.reshape(-1, 2)
        return points.tolist()
    
    def _mask_to_polygon_gpu(self, mask_gpu, orig_shape):
        """
        GPU 加速版本：在 GPU 上进行 mask 预处理（resize、threshold、面积检查），
        仅轮廓提取时转 CPU，避免频繁同步。
        
        Args:
            mask_gpu: PyTorch GPU 张量 (H, W) 或 (1, H, W)
            orig_shape: 目标形状 (h, w)
        
        Returns:
            轮廓点列表或 None
        """
        import torch
        import torch.nn.functional as F
        
        h, w = orig_shape
        
        # 确保是 2D 张量
        if mask_gpu.dim() == 3:
            mask_gpu = mask_gpu.squeeze(0)
        
        mh, mw = mask_gpu.shape[-2:]
        
        # GPU 上进行 resize（如果必要）
        if mh != h or mw != w:
            # 计算 letterbox 缩放比例
            scale = min(mh / h, mw / w)
            scaled_h = int(round(h * scale))
            scaled_w = int(round(w * scale))
            pad_top = (mh - scaled_h) // 2
            pad_left = (mw - scaled_w) // 2
            
            # GPU 上裁剪 letterbox padding
            mask_gpu = mask_gpu[pad_top: pad_top + scaled_h, pad_left: pad_left + scaled_w]
            
            # GPU 上 resize（使用 nearest 模式）
            mask_gpu = F.interpolate(
                mask_gpu.unsqueeze(0).unsqueeze(0),  # (1, 1, H, W)
                size=(h, w),
                mode='nearest'
            ).squeeze()  # 回到 (H, W)
        
        # GPU 上二值化
        mask_binary_gpu = (mask_gpu > 0.5).byte()  # uint8 on GPU
        
        # GPU 上的面积检查（仅 .sum() 和 .item() 产生同步）
        foreground_count = mask_binary_gpu.sum().item()
        total_pixels = h * w
        
        # 异常检测
        if foreground_count < 1 or foreground_count > int(0.99 * total_pixels):
            return None
        
        # 仅在需要时转 CPU 做轮廓提取（避免不必要的同步）
        if foreground_count > total_pixels * 0.05:
            # 转 CPU 进行连通域分析和轮廓提取
            mask_np = mask_binary_gpu.cpu().numpy().astype(np.uint8)
            
            # 连通域分析
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np)
            if num_labels > 1:
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
                mask_np = (labels == largest).astype(np.uint8)
        else:
            mask_np = mask_binary_gpu.cpu().numpy().astype(np.uint8)
        
        # 提取轮廓
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        
        contour = max(contours, key=cv2.contourArea)
        points = contour.reshape(-1, 2)
        return points.tolist()
    
    def _parse_segmentation(self, result, shape: tuple, inference_ms: float) -> dict:
        """解析实例分割结果"""
        h, w = shape[:2]
        detections = []

        if result.boxes is not None:
            boxes = result.boxes
            masks = result.masks

            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                cls_name = result.names.get(cls_id, str(cls_id))

                detection = {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "x": round(float(x1), 2),
                    "y": round(float(y1), 2),
                    "width": round(float(x2 - x1), 2),
                    "height": round(float(y2 - y1), 2),
                    "mask_contours": None,
                }
                if masks is not None and i < len(masks.data):
                    # 直接传递 PyTorch 张量（保留在 GPU），不立即转 CPU
                    # _mask_to_polygon 会自动检测并在 GPU 上处理
                    mask = masks.data[i]  # PyTorch 张量（GPU 或 CPU）
                    polygon = self._mask_to_polygon(mask, (h, w))

                    if polygon:
                        detection["mask_contours"] = [
                            [round(x,1), round(y,1)] for x,y in polygon
                        ] 
                detections.append(detection)

        return {
            "model_type": "segment",
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": round(inference_ms, 2),
            "image_width": w,
            "image_height": h,
            "error_code": 0,
            "error_message": None,
        }

    def _parse_obb(self, result, shape: tuple, inference_ms: float) -> dict:
        """解析定向边界框结果"""
        h, w = shape[:2]
        detections = []

        if result.obb is not None:
            obb = result.obb
            for i in range(len(obb)):
                # OBB: xywhr 格式 (cx, cy, w, h, rotation)
                xywhr = obb.xywhr[i].cpu().numpy()
                conf = float(obb.conf[i].cpu().numpy())
                cls_id = int(obb.cls[i].cpu().numpy())
                cls_name = result.names.get(cls_id, str(cls_id))

                cx, cy, bw, bh, angle = xywhr
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "x": round(float(cx - bw / 2), 2),
                    "y": round(float(cy - bh / 2), 2),
                    "width": round(float(bw), 2),
                    "height": round(float(bh), 2),
                    "angle": round(float(np.degrees(angle)), 2),
                })

        return {
            "model_type": "obb",
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": round(inference_ms, 2),
            "image_width": w,
            "image_height": h,
            "error_code": 0,
            "error_message": None,
        }

    def _parse_classification(self, result, shape: tuple, inference_ms: float) -> dict:
        """解析分类结果"""
        h, w = shape[:2]
        detections = []

        if result.probs is not None:
            probs = result.probs
            top5_indices = probs.top5
            top5_confs = probs.top5conf.cpu().numpy()

            for idx, conf in zip(top5_indices, top5_confs):
                cls_name = result.names.get(idx, str(idx))
                detections.append({
                    "class_id": int(idx),
                    "class_name": cls_name,
                    "confidence": round(float(conf), 4),
                })

        return {
            "model_type": "classify",
            "detections": detections,
            "detection_count": len(detections),
            "inference_time_ms": round(inference_ms, 2),
            "image_width": w,
            "image_height": h,
            "error_code": 0,
            "error_message": None,
        }
