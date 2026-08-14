import cv2
import numpy as np
import threading
import queue
import time

class KalmanFilter:
    """即插即用的卡尔曼滤波器类"""

    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self._init_params()

    def _init_params(self):
        # 状态转移矩阵
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]], dtype=np.float32)

        # 测量矩阵
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]], dtype=np.float32)

        # 噪声协方差矩阵
        self.kf.processNoiseCov = (1e-4 * np.eye(4)).astype(np.float32)
        self.kf.measurementNoiseCov = (1e-1 * np.eye(2)).astype(np.float32)

        # 初始状态
        self.kf.statePost = np.array([[np.nan], [np.nan], [0], [0]], dtype=np.float32)

        # 增大初始位置不确定性
        self.kf.errorCovPost = np.diag([1e4, 1e4, 1e2, 1e2]).astype(np.float32)

    def predict(self):
        """执行预测阶段"""
        return self.kf.predict()

    def update(self, measurement):
        """使用测量值更新滤波器"""
        self.kf.correct(np.array(measurement, dtype=np.float32))
        return self.kf.statePost

    def is_initialized(self):
        """检查滤波器是否已初始化"""
        return not np.isnan(self.kf.statePost[0])

    @property
    def state(self):
        """返回当前状态（x, y, vx, vy）"""
        return self.kf.statePost.flatten()


class AdaptiveTracker:
    """自适应跟踪器，整合检测和跟踪逻辑"""

    def __init__(self):
        self.kalman_filter = KalmanFilter()
        self.last_detection = None  # 最后检测位置 (x, y)
        self.track_size = (0, 0)  # 跟踪目标尺寸 (w, h)
        self.lost_count = 0  # 目标丢失计数器
        self.max_lost = 10  # 最大允许丢失帧数
        self.is_initialized = False  # 新增初始化标志

    def init_with_detection(self, detection, size):
        """用检测结果初始化跟踪器"""
        # self.last_detection = detection
        # self.track_size = size
        # self.kalman_filter.update(detection)
        # self.lost_count = 0
        initial_state = np.array([
            [detection[0]],  # x
            [detection[1]],  # y
            [0],  # vx
            [0]  # vy
        ], dtype=np.float32)

        # 手动初始化滤波器状态
        self.kalman_filter.kf.statePost = initial_state
        self.kalman_filter.kf.errorCovPost = np.diag([1e2, 1e2, 1e1, 1e1]).astype(np.float32)

        self.last_detection = detection
        self.track_size = size
        self.lost_count = 0
        self.is_initialized = True  # 设置初始化标志

    def get_prediction(self):
        """获取当前预测位置和边界框"""
        if not self.is_initialized:
            return None  # 未初始化时返回空
        state = self.kalman_filter.predict()
        x, y = int(state[0]), int(state[1])
        w, h = self.track_size
        return (x, y,
                x - w // 2, y - h // 2,
                x + w // 2, y + h // 2)

    def update_tracking(self, has_detection=False):
        """更新跟踪状态"""
        if has_detection:
            self.lost_count = 0
        else:
            self.lost_count += 1

        return self.lost_count < self.max_lost


class AsyncVideoWriter:
    def __init__(self, output_path, frame_size, fps=30):
        self.output_path = output_path
        self.frame_size = frame_size
        self.fps = fps
        self.frame_queue = queue.Queue(maxsize=100)  # 缓冲区大小
        self.writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, frame_size)
        self.stop_signal = False
        self.thread = threading.Thread(target=self._write_frames)
        self.thread.daemon = True
        self.thread.start()

    def _write_frames(self):
        while not self.stop_signal or not self.frame_queue.empty():
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                self.writer.write(frame)
            else:
                # 如果队列为空且没有停止信号，则短暂休眠以等待新帧
                time.sleep(0.01)

    def write(self, frame):
        self.frame_queue.put(frame)

    def stop(self):
        self.stop_signal = True
        self.thread.join()
        self.writer.release()
        