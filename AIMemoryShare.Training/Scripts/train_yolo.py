#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AIMemoryShare YOLO 训练脚本
使用 ultralytics 库进行 YOLO 模型训练
支持检测（detect）、分割（segment）、分类（classify）等任务
"""

import argparse
import sys
import os
import json


def detect_available_device():
    """
    自动检测可用的计算设备
    优先级：多 GPU > 单 GPU > CPU
    返回: (device, device_name)
      - ('0' 或 '0,1,...', 'NVIDIA GPU' / 'MAC GPU' 等) 如果有 GPU
      - ('cpu', 'CPU') 如果无 GPU
    """
    try:
        import torch
        
        # 检查 CUDA GPU
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            if gpu_count > 0:
                # 获取 GPU 信息
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                
                # 如果有多个 GPU，使用全部
                if gpu_count > 1:
                    device_str = ','.join(str(i) for i in range(gpu_count))
                    device_name = f"NVIDIA GPU (×{gpu_count})"
                    print(f"[INFO] 检测到 {gpu_count} 块 NVIDIA GPU: {gpu_name}, 内存: {gpu_memory:.1f}GB", flush=True)
                    return device_str, device_name
                else:
                    device_name = f"NVIDIA GPU ({gpu_name})"
                    print(f"[INFO] 检测到 1 块 NVIDIA GPU: {gpu_name}, 内存: {gpu_memory:.1f}GB", flush=True)
                    return '0', device_name
        
        # 检查 Metal GPU (Mac)
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print(f"[INFO] 检测到 Metal GPU (Mac)", flush=True)
            return 'mps', 'Metal GPU (Mac)'
    
    except ImportError:
        print(f"[WARN] PyTorch 未安装，无法检测 GPU，将使用 CPU", flush=True)
    except Exception as e:
        print(f"[WARN] GPU 检测失败: {e}，将使用 CPU", flush=True)
    
    # 默认使用 CPU
    print(f"[INFO] 未检测到 GPU，使用 CPU", flush=True)
    return 'cpu', 'CPU'


def detect_model_type(model_path):
    """
    根据模型文件名检测模型类型
    - 包含 '-cls' 或 'classify' → classify
    - 包含 '-seg' 或 'segment' → segment
    - 包含 '-obb' 或 'obb' → obb
    - 其他 → detect
    """
    filename = os.path.basename(model_path).lower()
    
    if '-cls' in filename or 'classify' in filename:
        return 'classify'
    if '-seg' in filename or 'segment' in filename:
        return 'segment'
    if '-obb' in filename or 'obb' in filename:
        return 'obb'
    
    return 'detect'


def validate_dataset_for_model_type(data_path, model_type):
    """
    验证数据集格式是否与模型类型匹配
    """
    if not os.path.exists(data_path):
        print(f"[ERROR] 数据集路径不存在: {data_path}", flush=True)
        return False
    
    # 对于 data.yaml 格式，直接使用
    if data_path.endswith('.yaml') or data_path.endswith('.yml'):
        return True
    
    # 对于目录路径，检查结构
    if os.path.isdir(data_path):
        if model_type == 'classify':
            # 分类模型需要 train/class* 结构
            train_dir = os.path.join(data_path, 'train')
            if not os.path.exists(train_dir):
                print(f"[ERROR] 分类数据集缺少 'train' 目录: {data_path}", flush=True)
                return False
            
            # 检查是否有类别子目录
            subdirs = [d for d in os.listdir(train_dir) 
                      if os.path.isdir(os.path.join(train_dir, d))]
            if not subdirs:
                print(f"[ERROR] 分类数据集 'train' 目录无类别子目录: {train_dir}", flush=True)
                return False
            
            return True
        else:
            # 检测/分割模型需要 images/labels 结构
            images_dir = os.path.join(data_path, 'images')
            if not os.path.exists(images_dir):
                print(f"[ERROR] 检测数据集缺少 'images' 目录: {data_path}", flush=True)
                return False
            
            return True
    
    return True


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 模型训练")
    parser.add_argument("--data",    required=True,  help="data.yaml 文件路径或数据集目录路径")
    parser.add_argument("--model",   required=True,  help="预训练模型文件路径 (.pt)")
    parser.add_argument("--epochs",  type=int, default=100, help="训练轮数")
    parser.add_argument("--batch",   type=int, default=16,  help="批次大小（-1 为自动）")
    parser.add_argument("--imgsz",   type=int, default=640, help="输入图像大小")
    parser.add_argument("--project", required=True,  help="训练输出根目录")
    parser.add_argument("--name",    required=True,  help="训练任务名称（输出子目录名）")
    parser.add_argument("--device",  default=None,   help="计算设备（自动/cpu/0/0,1 等），默认自动检测并优先使用 GPU")
    return parser.parse_args()


def create_training_callback(total_epochs):
    """
    创建 YOLO on_fit_epoch_end 回调，每个 epoch 结束后向 stdout 输出结构化 JSON。
    
    输出说明：
    - 直接从 trainer 对象读取指标，不依赖 YOLO 的文本显示格式
    - 损失名称列表由 trainer.loss_names 驱动（自适应任务类型）
    - 指标名称直接枚举 trainer.metrics 中的所有键（支持任意新增指标）
    - GPU 内存使用通过 trainer.cuda（CUDA 设备索引）获取
    - stage 字段标记为 "epoch"，用于与 batch 级别消息区分
    
    JSON 格式：{"stage":"epoch", "epoch":1, "total_epochs":100, "losses":{"box_loss":2.387,...}, 
                "metrics":{"precision":0.856,...}, "best_fitness":0.88, "gpu_memory":"10.2G"}
    """
    import torch
    
    # 预检查 CUDA 可用性（回调执行时避免重复检查）
    has_cuda = torch.cuda.is_available()
    
    def on_fit_epoch_end(trainer):
        try:
            epoch = trainer.epoch + 1  # YOLO epoch 为 0-based，转成 1-based
            progress = {
                "stage": "epoch",
                "epoch": epoch,
                "total_epochs": total_epochs,
            }

            # 1. 动态构建损失字典（从 trainer.loss_names 列表和 trainer.loss_items）
            if hasattr(trainer, "loss_names") and trainer.loss_names:
                loss_names = trainer.loss_names
                if hasattr(trainer, "loss_items") and trainer.loss_items is not None:
                    losses = trainer.loss_items
                    if hasattr(losses, "tolist"):
                        losses = losses.tolist()
                    else:
                        losses = list(losses)
                    
                    # 按 loss_names 列表长度映射，避免硬编码索引
                    loss_dict = {}
                    for i, name in enumerate(loss_names):
                        if i < len(losses):
                            try:
                                loss_dict[name] = round(float(losses[i]), 6)
                            except (ValueError, TypeError):
                                pass
                    if loss_dict:
                        progress["losses"] = loss_dict

            # 2. 自动探测并收集所有验证指标（无需硬编码）
            if hasattr(trainer, "metrics") and trainer.metrics:
                metrics_dict = {}
                for key, value in trainer.metrics.items():
                    try:
                        # 过滤掉仅包含默认值 0.0 的无效指标
                        val = float(value)
                        if val != 0.0 or key in [
                            "metrics/precision(B)", "metrics/recall(B)",
                            "metrics/mAP50(B)", "metrics/mAP50-95(B)",
                            "metrics/accuracy_top1", "metrics/accuracy_top5"
                        ]:
                            metrics_dict[key] = round(val, 6)
                    except (ValueError, TypeError):
                        pass
                
                if metrics_dict:
                    progress["metrics"] = metrics_dict

            # 3. 添加最佳 fitness（当前为止的最优模型评分）
            if hasattr(trainer, "best_fitness"):
                progress["best_fitness"] = round(float(trainer.best_fitness), 6)

            # 4. GPU 内存使用（支持多 GPU）
            if has_cuda:
                try:
                    # 获取当前训练使用的设备（通常是 0，但尊重 trainer.cuda 配置）
                    device_id = trainer.cuda if hasattr(trainer, "cuda") and isinstance(trainer.cuda, int) else 0
                    mem_reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
                    progress["gpu_memory"] = f"{mem_reserved:.2f}G"
                except Exception:
                    pass

            print(f"##AIMEMORYSHARE##{json.dumps(progress)}", flush=True)
        except Exception as e:
            # 回调异常不影响训练主流程（仅警告，不中断）
            print(f"[WARN] Epoch 回调异常: {e}", flush=True)

    return on_fit_epoch_end


def create_batch_callback(total_epochs):
    """
    创建 YOLO on_train_batch_end 回调，每个训练 batch 完成后向 stdout 输出轻量级 JSON。
    
    功能：
    - A. 实时 loss 跟踪：逐 batch 汇报损失值
    - B. 早期异常检测：检测 NaN/inf 损失并告警
    - C. 训练速度估算：根据 batch 完成进度推算总耗时
    
    JSON 格式：{"stage":"batch", "epoch":1, "batch":10, "total_batches":193, 
                "losses":{"box_loss":2.387,...}, "batch_progress":0.052, "eta_seconds":1234}
    """
    import math
    import time
    
    has_cuda = False
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except:
        pass
    
    start_time = time.time()
    epoch_batch_times = []  # 记录每个 batch 的耗时（用于 ETA 估算）
    
    def on_train_batch_end(trainer):
        try:
            epoch = trainer.epoch + 1
            batch = trainer.iteration % trainer.nb + 1  # YOLO 的 batch 索引
            total_batches = trainer.nb
            
            progress = {
                "stage": "batch",
                "epoch": epoch,
                "batch": batch,
                "total_batches": total_batches,
            }

            # 1. 动态构建损失字典
            if hasattr(trainer, "loss_items") and trainer.loss_items is not None:
                losses = trainer.loss_items
                if hasattr(losses, "tolist"):
                    losses = losses.tolist()
                else:
                    losses = list(losses)
                
                loss_dict = {}
                has_nan = False
                
                if hasattr(trainer, "loss_names") and trainer.loss_names:
                    for i, name in enumerate(trainer.loss_names):
                        if i < len(losses):
                            try:
                                val = float(losses[i])
                                # 检测 NaN 或 inf
                                if math.isnan(val) or math.isinf(val):
                                    has_nan = True
                                    loss_dict[name] = "NaN" if math.isnan(val) else "Inf"
                                else:
                                    loss_dict[name] = round(val, 6)
                            except (ValueError, TypeError):
                                pass
                
                if loss_dict:
                    progress["losses"] = loss_dict
                    
                    # B. 异常检测：如果发现 NaN/Inf，立即告警
                    if has_nan:
                        progress["warning"] = "NaN/Inf detected in loss!"
                        print(f"[ERROR] 训练异常：检测到 NaN/Inf 损失 (Epoch={epoch}, Batch={batch})", flush=True)

            # C. 训练速度估算
            current_time = time.time()
            epoch_batch_times.append(current_time)
            
            # 计算 batch 进度与 ETA
            batch_progress = batch / total_batches if total_batches > 0 else 0
            progress["batch_progress"] = round(batch_progress, 4)
            
            # 基于最近 10 个 batch 的平均耗时估算剩余时间
            if len(epoch_batch_times) > 10:
                recent_times = epoch_batch_times[-10:]
                avg_batch_time = (recent_times[-1] - recent_times[0]) / len(recent_times)
                remaining_batches = total_batches - batch
                eta_seconds = int(remaining_batches * avg_batch_time)
                progress["eta_seconds"] = eta_seconds
            
            # GPU 内存（轻量级，仅 batch 级别一次性读取，不必每 batch 都读）
            if has_cuda and batch % 10 == 0:  # 每 10 个 batch 采样一次
                try:
                    device_id = trainer.cuda if hasattr(trainer, "cuda") and isinstance(trainer.cuda, int) else 0
                    mem_reserved = torch.cuda.memory_reserved(device_id) / (1024 ** 3)
                    progress["gpu_memory"] = f"{mem_reserved:.2f}G"
                except Exception:
                    pass

            print(f"##AIMEMORYSHARE##{json.dumps(progress)}", flush=True)
        except Exception as e:
            # 回调异常不影响训练主流程
            print(f"[WARN] Batch 回调异常: {e}", flush=True)

    return on_train_batch_end


def main():
    args = parse_args()

    # 自动检测模型类型
    model_type = detect_model_type(args.model)
    
    # 验证输入文件
    if not os.path.exists(args.model):
        print(f"[ERROR] 预训练模型文件不存在: {args.model}", flush=True)
        sys.exit(1)

    # 验证数据集与模型类型匹配
    if not validate_dataset_for_model_type(args.data, model_type):
        print(f"[ERROR] 数据集格式与模型类型 '{model_type}' 不匹配", flush=True)
        sys.exit(1)

    # 确保输出目录存在
    os.makedirs(args.project, exist_ok=True)

    # 自动检测设备（优先 GPU）
    if args.device is None:
        device, device_name = detect_available_device()
    else:
        device = args.device
        device_name = f"用户指定: {device}"

    print(f"[INFO] 开始训练", flush=True)
    print(f"[INFO] 模型类型: {model_type}", flush=True)
    print(f"[INFO] 数据集: {args.data}", flush=True)
    print(f"[INFO] 模型: {args.model}", flush=True)
    print(f"[INFO] Epochs: {args.epochs}, Batch: {args.batch}, ImgSize: {args.imgsz}", flush=True)
    print(f"[INFO] 计算设备: {device_name}", flush=True)
    print(f"[INFO] 输出目录: {os.path.join(args.project, args.name)}", flush=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 未找到 ultralytics 库，请检查 Python 环境", flush=True)
        sys.exit(1)

    # 加载预训练模型
    model = YOLO(args.model)

    # 注册两个回调
    # 1. on_train_batch_end：逐 batch 汇报损失（实时性强，支持异常检测与 ETA 估算）
    model.add_callback("on_train_batch_end", create_batch_callback(args.epochs))
    # 2. on_fit_epoch_end：每 epoch 结束汇报完整验证指标与最佳 fitness
    model.add_callback("on_fit_epoch_end", create_training_callback(args.epochs))

    # 处理设备参数（YOLO 接受 int 或字符串）
    if isinstance(device, str) and device.isdigit():
        device = int(device)

    # 开始训练（YOLO 标准 stdout 输出，C# 侧解析 epoch 进度）
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
        device=device,
        exist_ok=True,   # 允许覆盖同名任务
        verbose=True
    )

    # 输出最终结果路径，方便 C# 侧定位
    save_dir = str(results.save_dir) if hasattr(results, "save_dir") else os.path.join(args.project, args.name)
    print(f"[DONE] 训练完成，结果保存至: {save_dir}", flush=True)
    # 转换 .TensorRT
    if(device == 'cpu'):
        print("[INFO] 训练在 CPU 上完成，跳过 TensorRT 转换", flush=True)
        return
    try:
        # load model
        model = YOLO(os.path.join(save_dir, "weights/best.pt"))
        # export to tensorrt
        model.export(format="engine", imgsz=args.imgsz, device=device,dynamic=False,opset=12)
        print(f"[DONE] 模型转换完成，TensorRT 引擎保存至: {os.path.join(save_dir, 'weights/best.engine')}", flush=True)
    except:   
        print("[ERROR] 模型转换失败，未找到 ultralytics 库", flush=True)

if __name__ == "__main__":
    # 强制 stdout/stderr 使用 UTF-8 无缓冲输出，确保 C# 侧实时读取
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
    main()
