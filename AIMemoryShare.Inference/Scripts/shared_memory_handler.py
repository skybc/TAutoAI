"""
共享内存处理器 - Python 端
负责读写 Windows 命名共享内存，与 C# AiClient 通信。
使用 Win32 API 实现，与 C# 端 CreateFileMapping 兼容。

共享内存布局：
  [Header (固定大小)] [ImageData (可变)] ... [ResultData (偏移 50MB 处)]

Header 结构（按字节偏移，小端序）：
  0:  command          (int32)   - 指令码
  4:  image_width      (int32)
  8:  image_height     (int32)
  12: image_channels   (int32)
  16: image_size       (int64)
  24: result_size      (int64)
  32: error_code       (int32)
  36: confidence_threshold (float32)
  40: iou_threshold    (float32)
  44: model_type       (int32)
  总大小: 48 字节
"""

import struct
import logging
import numpy as np
import ctypes
from ctypes import wintypes

try:
    import win32event
    import win32api
    import pywintypes
except ImportError:
    raise ImportError("需要安装 pywin32: pip install pywin32")

logger = logging.getLogger(__name__)

# Win32 API 常量
FILE_MAP_ALL_ACCESS = 0xF001F
INVALID_HANDLE_VALUE = -1

# Win32 API 函数
kernel32 = ctypes.windll.kernel32
OpenFileMapping = kernel32.OpenFileMappingW
OpenFileMapping.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
OpenFileMapping.restype = wintypes.HANDLE

MapViewOfFile = kernel32.MapViewOfFile
MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
MapViewOfFile.restype = wintypes.LPVOID

UnmapViewOfFile = kernel32.UnmapViewOfFile
UnmapViewOfFile.argtypes = [wintypes.LPVOID]
UnmapViewOfFile.restype = wintypes.BOOL

CloseHandle = kernel32.CloseHandle
CloseHandle.argtypes = [wintypes.HANDLE]
CloseHandle.restype = wintypes.BOOL

# Header 格式: 3*int32 + int32 + 2*int64 + int32 + 2*float32 + int32 + int32 (InitializationState)
HEADER_FORMAT = "<iiiiqqi ffi i"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 52 bytes

# 图像数据区偏移（紧跟 Header）
IMAGE_DATA_OFFSET = HEADER_SIZE

# 结果数据区偏移（固定 50MB）
RESULT_DATA_OFFSET = 52_428_800

# 指令码
CMD_IDLE = 0
CMD_INFERENCE_REQUEST = 1
CMD_INFERENCE_COMPLETE = 2
CMD_ERROR = 3
CMD_EXIT = 255


class SharedMemoryHandler:
    """Windows 命名共享内存读写器（使用 Win32 API）"""

    def __init__(self, shm_name: str):
        """
        Args:
            shm_name: 共享内存名称（如 aimemoryshare_detect_12345）
        """
        self.shm_name = shm_name
        self._hFileMapping = None
        self._pMapBaseAddress = None
        self._request_event = None
        self._response_event = None

    def connect(self):
        """连接到已由 C# 端创建的共享内存和事件"""
        # 使用 Win32 API 打开命名共享内存
        try:
            self._hFileMapping = OpenFileMapping(FILE_MAP_ALL_ACCESS, False, self.shm_name)
            if not self._hFileMapping:
                error_code = ctypes.get_last_error()
                raise RuntimeError(f"无法打开共享内存 '{self.shm_name}': ErrorCode {error_code}")
            
            # 映射共享内存到进程地址空间（大小为0表示映射整个共享内存）
            self._pMapBaseAddress = MapViewOfFile(self._hFileMapping, FILE_MAP_ALL_ACCESS, 0, 0, 0)
            if not self._pMapBaseAddress:
                error_code = ctypes.get_last_error()
                CloseHandle(self._hFileMapping)
                raise RuntimeError(f"无法映射共享内存 '{self.shm_name}': ErrorCode {error_code}, 可能是权限或大小不匹配")
        except Exception as e:
            raise RuntimeError(f"无法打开共享内存 '{self.shm_name}': {e}")

        # 打开命名事件
        request_event_name = f"{self.shm_name}_request"
        response_event_name = f"{self.shm_name}_response"

        try:
            self._request_event = win32event.OpenEvent(
                win32event.EVENT_ALL_ACCESS, False, request_event_name
            )
            self._response_event = win32event.OpenEvent(
                win32event.EVENT_ALL_ACCESS, False, response_event_name
            )
        except pywintypes.error as e:
            raise RuntimeError(f"无法打开同步事件: {e}")

        logger.info(f"已连接共享内存: {self.shm_name}")

    def wait_request(self, timeout_ms: int = 5000) -> bool:
        """
        等待推理请求信号
        Returns: True 表示收到信号, False 表示超时
        """
        if self._request_event is None:
            raise RuntimeError("未连接")
        result = win32event.WaitForSingleObject(self._request_event, timeout_ms)
        return result == win32event.WAIT_OBJECT_0

    def signal_response(self):
        """发送推理完成信号"""
        if self._response_event is None:
            raise RuntimeError("未连接")
        win32event.SetEvent(self._response_event)

    def read_header(self) -> dict:
        """读取 Header 结构"""
        if self._pMapBaseAddress is None:
            raise RuntimeError("未连接")

        # 从共享内存读取 Header（偏移0）
        header_bytes = ctypes.string_at(self._pMapBaseAddress, HEADER_SIZE)
        values = struct.unpack(HEADER_FORMAT, header_bytes)

        return {
            "command": values[0],
            "image_width": values[1],
            "image_height": values[2],
            "image_channels": values[3],
            "image_size": values[4],
            "result_size": values[5],
            "error_code": values[6],
            "confidence_threshold": values[7],
            "iou_threshold": values[8],
            "model_type": values[9],
            "initialization_state": values[10] if len(values) > 10 else 0,
        }

    def read_image(self, header: dict) -> np.ndarray:
        """
        从共享内存读取图像数据
        Returns: numpy 数组 (H, W, C) 或 (H, W)
        """
        if self._pMapBaseAddress is None:
            raise RuntimeError("未连接")

        width = header["image_width"]
        height = header["image_height"]
        channels = header["image_channels"]
        image_size = header["image_size"]

        # 从共享内存读取图像数据（偏移 IMAGE_DATA_OFFSET）
        # 直接用整数地址算术计算偏移
        image_data_address = int(self._pMapBaseAddress) + IMAGE_DATA_OFFSET
        image_bytes = ctypes.string_at(image_data_address, image_size)

        image = np.frombuffer(image_bytes, dtype=np.uint8)

        if channels == 1:
            image = image.reshape((height, width))
        else:
            image = image.reshape((height, width, channels))

        return image

    def write_result(self, json_bytes: bytes):
        """写入推理结果 JSON 到共享内存"""
        if self._pMapBaseAddress is None:
            raise RuntimeError("未连接")

        # 读取当前 Header
        header_bytes = bytearray(ctypes.string_at(self._pMapBaseAddress, HEADER_SIZE))

        # 修改 result_size (偏移 24, int64)
        struct.pack_into("<q", header_bytes, 24, len(json_bytes))
        # 修改 command (偏移 0, int32)
        struct.pack_into("<i", header_bytes, 0, CMD_INFERENCE_COMPLETE)
        # 修改 error_code (偏移 32, int32)
        struct.pack_into("<i", header_bytes, 32, 0)

        # 写回 Header（偏移0）
        ctypes.memmove(self._pMapBaseAddress, bytes(header_bytes), HEADER_SIZE)

        # 写入结果数据（偏移 RESULT_DATA_OFFSET）
        result_data_address = int(self._pMapBaseAddress) + RESULT_DATA_OFFSET
        ctypes.memmove(result_data_address, json_bytes, len(json_bytes))

    def write_error(self, error_code: int, error_message: str):
        """写入错误信息到共享内存"""
        if self._pMapBaseAddress is None:
            raise RuntimeError("未连接")

        error_bytes = error_message.encode("utf-8")

        # 读取当前 Header
        header_bytes = bytearray(ctypes.string_at(self._pMapBaseAddress, HEADER_SIZE))

        # 修改 command = ERROR
        struct.pack_into("<i", header_bytes, 0, CMD_ERROR)
        # 修改 error_code
        struct.pack_into("<i", header_bytes, 32, error_code)
        # 修改 result_size
        struct.pack_into("<q", header_bytes, 24, len(error_bytes))

        # 写回 Header
        ctypes.memmove(self._pMapBaseAddress, bytes(header_bytes), HEADER_SIZE)

        # 写入错误信息
        error_data_address = int(self._pMapBaseAddress) + RESULT_DATA_OFFSET
        ctypes.memmove(error_data_address, error_bytes, len(error_bytes))

    def close(self):
        """关闭共享内存和事件"""
        # 关闭 Win32 资源
        if self._pMapBaseAddress is not None:
            try:
                UnmapViewOfFile(self._pMapBaseAddress)
            except Exception:
                pass
            self._pMapBaseAddress = None

        if self._hFileMapping is not None:
            try:
                CloseHandle(self._hFileMapping)
            except Exception:
                pass
            self._hFileMapping = None

        for event in (self._request_event, self._response_event):
            if event is not None:
                try:
                    win32api.CloseHandle(event)
                except Exception:
                    pass

        self._request_event = None
        self._response_event = None
        logger.info(f"共享内存已关闭: {self.shm_name}")

    def set_initialization_state(self, state: int):
        """
        设置初始化状态标志位
        state: 0=未初始化, 1=初始化中, 2=初始化完成, 3=初始化失败
        """
        if self._pMapBaseAddress is None:
            raise RuntimeError("未连接")

        try:
            # 读取当前 Header
            header_bytes = bytearray(ctypes.string_at(self._pMapBaseAddress, HEADER_SIZE))
            # 修改 initialization_state (偏移 48, int32)
            struct.pack_into("<i", header_bytes, 48, state)
            # 写回 Header
            ctypes.memmove(self._pMapBaseAddress, bytes(header_bytes), HEADER_SIZE)
            logger.debug(f"设置初始化状态: {state}")
        except Exception as e:
            logger.error(f"设置初始化状态失败: {e}")
