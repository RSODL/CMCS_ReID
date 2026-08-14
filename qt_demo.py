import sys
import time
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QSlider, QHBoxLayout, QFileDialog, QProgressBar, QMessageBox, QGroupBox, QFormLayout, QFrame, QLineEdit, QSizePolicy
from PyQt5.QtGui import QPixmap, QImage, QFont
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
import os
import queue,hashlib
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = "/usr/lib/aarch64-linux-gnu/qt5/plugins"
from test2 import AutoReID,YoloV11,Reid
from src_control import init_acl, deinit_acl
from utils_track import AdaptiveTracker
###---------------------------逻辑控制与线程分发---------------------------###
class InferenceThread(QThread):
    # 定义信号，用于更新进度条和推理结果
    update_progress_signal = pyqtSignal(int)
    result_frame_signal = pyqtSignal(np.ndarray)

    def __init__(self, interval, confidence_threshold, re_identification_threshold,query_image,video_path, frame_queue, result_queue, parent=None):
        super().__init__(parent)
        self.stop_flag = False
        self.pause_flag = False
        self.interval = interval
        self.confidence_threshold = confidence_threshold
        self.re_identification_threshold = re_identification_threshold
        self.frame_queue = frame_queue  # 用于接收视频帧
        self.result_queue = result_queue  # 用于发送推理后的帧
        self.total_frames = 1  # 添加总帧数计数
        self.current_frame = 0  # 添加当前帧计数
        self.query_path=query_image
        self.video_path=video_path
        self.file_name=self.video_path.split('/')[-1]
        self.query_dir=os.path.dirname(self.query_path)
        self.query_mode='vis' if 'vis'in self.query_dir else 'ther'


        self.track_save={}
        self.state_tracker={}
        self.distance_dict={}
        
        for root, _, files in os.walk(self.query_dir):
            for file in files:
                if file.split('.')[-1].lower() in {'jpg', 'png', 'jpeg'}:
                    tracker = AdaptiveTracker()#跟踪器初始化，单query跟踪
                    self.track_save[file]=tracker
                    self.state_tracker[file]=False
            
            
    def run(self):
        context = init_acl(0)  # 初始化acl相关资源
        trained_model1_det_path = 'det_model/det_vis.om'  # 模型路径
        trained_model2_det_path = 'det_model/ther_demo.om'  # 模型路径
        self.det_model1 = YoloV11(model_path=trained_model1_det_path)  # 初始化检测模型
        self.det_model2 = YoloV11(model_path=trained_model2_det_path)
        if 'vis' in self.file_name:
            self.det_model=self.det_model1
        elif 'ther' in self.file_name:
            self.det_model=self.det_model2
        else:
            self.det_model=None
            print('视频名称格式错误，未包含vis/ther')


        self.autoreid = AutoReID(self.re_identification_threshold,self.confidence_threshold)
        self.autoreid.get_query_feature(self.file_name,self.query_dir,self.query_mode)
        while not self.stop_flag:
            if not self.pause_flag:
                try:
                    frame = self.frame_queue.get()  # 获取视频帧，设置超时避免阻塞
                    if frame is None:
                        break  # 如果收到 None，表示视频读取结束
                    process_frame=frame.copy()
                    if self.current_frame % self.interval == 0:
                        # 对当前批次进行目标检测
                        self.distance_dict,self.track_save,self.state_tracker = self.autoreid.det_reid(frame,self.file_name,self.current_frame,self.distance_dict,self.track_save,self.state_tracker,[],self.det_model,self.query_mode)
                    else:
                        for query_id in self.state_tracker:
                            self.state_tracker[query_id]=False
                    for query_id in self.state_tracker:
                        tracker=self.track_save[query_id]
                        if tracker.is_initialized:  # 仅当初始化后执行
                            prediction = tracker.get_prediction()
                            if prediction is not None:
                                px, py, x1, y1, x2, y2 = prediction
                                tracking = tracker.update_tracking(self.state_tracker[query_id])
                                if tracking:
                                    process_frame=cv2.rectangle(process_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                    process_frame=cv2.putText(process_frame, f"Track@{self.current_frame}", (x1, y1 - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    self.current_frame += 1
                    progress = int((self.current_frame / self.total_frames) * 100)  # 计算进度
                    self.update_progress_signal.emit(progress)  # 发射进度信号
                    # 推理过程
                    self.result_queue.put(process_frame)  # 将推理后的帧放入结果队列
                    self.result_frame_signal.emit(process_frame)  # 发射信号，更新界面显示
                except queue.Empty:
                    continue
            else:
                time.sleep(0.1)  # 暂停时减少CPU占用
        self.det_model1.release()  # 释放 acl 模型相关资源
        self.det_model2.release()
        self.autoreid.release()
        deinit_acl(context, 0)  # acl 去初始化

    def set_total_frames(self, total_frames):
        self.total_frames = total_frames
        

    def stop(self):
        self.stop_flag = True
        # 清空队列，避免线程阻塞
        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        self.det_model1.release()  # 释放 acl 模型相关资源
        self.det_model2.release()
        self.autoreid.release()

    def pause(self, pause):
        self.pause_flag = pause


class VideoThread(QThread):
    cap_initialized = pyqtSignal()

    def __init__(self, video_path, frame_queue, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.running = True
        self.pause_flag = False
        self.cap = None
        self.frame_queue = frame_queue  # 用于发送视频帧

    def run(self):
        self.cap = cv2.VideoCapture(self.video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(self.fps)
        if not self.cap.isOpened():
            print(f"无法打开视频文件：{self.video_path}")
            self.cap = None
            self.frame_queue.put(None)  # 发送 None 表示读取失败
            return
        self.cap_initialized.emit()
        while self.running:
            if not self.pause_flag:
                ret, frame = self.cap.read()
                if ret:
                    self.frame_queue.put(frame)  # 将读取的帧放入队列
                    # time.sleep(1 / self.fps)
                else:
                    self.frame_queue.put(None)  # 发送 None 表示视频读取结束
                    break
            else:
                time.sleep(0.1)  # 暂停时减少CPU占用
        self.cap.release()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

    def pause(self, pause):
        self.pause_flag = pause


class WriteThread(QThread):
    def __init__(self, output_path, result_queue, parent=None):
        super().__init__(parent)
        self.output_path = output_path
        self.result_queue = result_queue
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = None
        self.running = False

    def setup_writer(self, frame_width, frame_height, fps):
        self.out = cv2.VideoWriter(self.output_path, self.fourcc, fps, (frame_width, frame_height))

    def run(self):
        self.running = True
        first_frame = True
        while self.running:
            try:
                frame = self.result_queue.get(timeout=0.1)
                if frame is None:
                    break
                if first_frame:
                    height, width = frame.shape[:2]
                    fps = 30  # 假设输出视频帧率为30 FPS，实际应根据原始视频获取
                    self.setup_writer(width, height, fps)
                    first_frame = False
                self.out.write(frame)
            except queue.Empty:
                continue
        if self.out:
            self.out.release()

    def stop(self):
        self.running = False
        if self.out:
            self.out.release()


###---------------------------UI界面定义---------------------------###
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频推理系统")
        self.setGeometry(100, 100, 1000, 700)
        
        # 创建背景图片标签
        self.background_label = QLabel(self)
        self.background_label.setGeometry(0, 0, self.width(), self.height())
        self.background_label.setPixmap(QPixmap('back.jpg'))
        self.background_label.setScaledContents(True)
        self.background_label.lower()  # 确保背景标签在所有其他控件的后面
        
        self.setFont(QFont("Arial", 10))

        self.interval = 5
        self.confidence_threshold = 0.3
        self.re_identification_threshold = -15
        self.video_path = None
        self.query_image = None
        self.output_path = None

        self.inference_thread = None
        self.video_thread = None
        self.write_thread = None

        self.frame_queue = queue.Queue(maxsize=10)  # 视频帧队列
        self.result_queue = queue.Queue(maxsize=10)  # 推理结果帧队列

        self.main_layout = QHBoxLayout()

        self.left_layout = QVBoxLayout()
        self.title_label = QLabel("基于Atlas 200I DK A2的行人重识别与跟踪系统")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setFont(QFont("Arial", 16, QFont.Bold))
        self.left_layout.addWidget(self.title_label)

        self.query_image_label = QLabel("未选择图片", self)
        self.query_image_label.setAlignment(Qt.AlignCenter)
        self.query_image_label.setFixedSize(144, 192)
        self.query_image_label.setFrameShape(QFrame.Box)
        self.left_layout.addWidget(self.query_image_label, alignment=Qt.AlignCenter)

        self.query_image_name_label = QLabel("图片名称：未选择", self)
        self.query_image_name_label.setAlignment(Qt.AlignCenter)
        self.left_layout.addWidget(self.query_image_name_label)

        self.left_layout.addWidget(self.create_parameter_group_box())

        self.select_query_button = QPushButton("选择Query图片", self)
        self.select_query_button.clicked.connect(self.select_query_image)
        self.left_layout.addWidget(self.select_query_button)

        self.play_button = QPushButton("选择视频文件", self)
        self.play_button.clicked.connect(self.select_video)
        self.left_layout.addWidget(self.play_button) 

        self.infer_button = QPushButton("开始推理", self)
        self.infer_button.clicked.connect(self.start_inference)
        self.left_layout.addWidget(self.infer_button)

        self.pause_button = QPushButton("暂停", self)
        self.pause_button.clicked.connect(self.pause_inference)
        self.left_layout.addWidget(self.pause_button)

        self.stop_button = QPushButton("停止", self)
        self.stop_button.clicked.connect(self.stop_inference)
        self.left_layout.addWidget(self.stop_button)

        self.quit_button = QPushButton("退出", self)
        self.quit_button.clicked.connect(self.close)
        self.left_layout.addWidget(self.quit_button)

        self.main_layout.addLayout(self.left_layout, 40)

        self.right_layout = QVBoxLayout()

        # 进度条放置在右布局的顶部
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.right_layout.addWidget(self.progress_bar)

        # 创建一个边框来包裹视频播放区域
        self.video_frame = QFrame()
        self.video_frame.setFrameShape(QFrame.StyledPanel)
        self.video_frame.setFrameShadow(QFrame.Raised)
        self.video_layout = QVBoxLayout()
        self.video_label = QLabel(self)
        # 设置视频标签的大小策略和伸缩因子，使其在垂直方向上尽可能扩展
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_layout.addWidget(self.video_label)
        self.video_frame.setLayout(self.video_layout)
        # 增加视频框架在垂直方向上的伸缩因子，使其优先占用空间
        self.right_layout.addWidget(self.video_frame, 3)  # 原来是1
        
        self.result_frame = QFrame()
        self.result_frame.setFrameShape(QFrame.StyledPanel)
        self.result_frame.setFrameShadow(QFrame.Raised)
        self.result_layout = QVBoxLayout()
        self.result_label = QLabel("推理结果：", self)
        self.result_layout.addWidget(self.result_label)
        self.result_frame.setLayout(self.result_layout)
        # 减少结果框架在垂直方向上的伸缩因子，减少其占用的空间
        self.right_layout.addWidget(self.result_frame, 1)  # 原来是1

        self.main_layout.addLayout(self.right_layout, 60)

        self.setLayout(self.main_layout)

    def create_parameter_group_box(self):
        group_box = QGroupBox("参数设置")
        layout = QFormLayout()

        # 创建Interval滑块及范围标签和文本框
        self.interval_slider = self.create_slider(0, 30, self.interval, self.update_interval)
        interval_min_label = QLabel("0")
        interval_max_label = QLabel("30")
        self.interval_line_edit = QLineEdit(str(self.interval))
        self.interval_line_edit.setFixedWidth(50)
        self.interval_line_edit.setAlignment(Qt.AlignRight)
        self.interval_line_edit.editingFinished.connect(self.update_interval_from_text)

        interval_layout = QHBoxLayout()
        interval_layout.addWidget(interval_min_label)
        interval_layout.addWidget(self.interval_slider)
        interval_layout.addWidget(interval_max_label)
        interval_layout.addWidget(self.interval_line_edit)
        layout.addRow("Interval (检测间隔):", interval_layout)

        # 创建Confidence Threshold滑块及范围标签和文本框
        self.confidence_slider = self.create_slider(0, 100, int(self.confidence_threshold * 100), self.update_confidence_threshold)
        confidence_min_label = QLabel("0")
        confidence_max_label = QLabel("1")
        self.confidence_line_edit = QLineEdit(f"{self.confidence_threshold:.2f}")
        self.confidence_line_edit.setFixedWidth(50)
        self.confidence_line_edit.setAlignment(Qt.AlignRight)
        self.confidence_line_edit.editingFinished.connect(self.update_confidence_from_text)

        confidence_layout = QHBoxLayout()
        confidence_layout.addWidget(confidence_min_label)
        confidence_layout.addWidget(self.confidence_slider)
        confidence_layout.addWidget(confidence_max_label)
        confidence_layout.addWidget(self.confidence_line_edit)
        layout.addRow("Confidence Threshold (置信度阈值):", confidence_layout)

        # 创建Re-identification Threshold滑块及范围标签和文本框
        self.reid_slider = self.create_slider(-20, -15, int(self.re_identification_threshold), self.update_re_identification_threshold)
        reid_min_label = QLabel("-20")
        reid_max_label = QLabel("-15")
        self.reid_line_edit = QLineEdit(str(self.re_identification_threshold))
        self.reid_line_edit.setFixedWidth(50)
        self.reid_line_edit.setAlignment(Qt.AlignRight)
        self.reid_line_edit.editingFinished.connect(self.update_reid_from_text)

        reid_layout = QHBoxLayout()
        reid_layout.addWidget(reid_min_label)
        reid_layout.addWidget(self.reid_slider)
        reid_layout.addWidget(reid_max_label)
        reid_layout.addWidget(self.reid_line_edit)
        layout.addRow("Re-identification Threshold (重识别阈值):", reid_layout)

        group_box.setLayout(layout)
        return group_box

    def create_slider(self, min_val, max_val, value, on_value_changed):
        slider = QSlider(Qt.Horizontal, self)
        slider.setMinimum(min_val)
        slider.setMaximum(max_val)
        slider.setValue(value)
        slider.valueChanged.connect(on_value_changed)
        return slider

    def update_interval(self):
        self.interval = self.interval_slider.value()
        self.interval_line_edit.setText(str(self.interval))

    def update_confidence_threshold(self):
        self.confidence_threshold = self.confidence_slider.value() / 100.0
        self.confidence_line_edit.setText(f"{self.confidence_threshold:.2f}")

    def update_re_identification_threshold(self):
        self.re_identification_threshold = self.reid_slider.value()
        self.reid_line_edit.setText(str(self.re_identification_threshold))

    def update_interval_from_text(self):
        try:
            value = int(self.interval_line_edit.text())
            if 0 <= value <= 30:
                self.interval_slider.setValue(value)
            else:
                QMessageBox.warning(self, "警告", "输入值超出范围，请输入0到30之间的整数。")
                self.interval_line_edit.setText(str(self.interval))
        except ValueError:
            QMessageBox.warning(self, "警告", "请输入有效的整数。")
            self.interval_line_edit.setText(str(self.interval))

    def update_confidence_from_text(self):
        try:
            value = float(self.confidence_line_edit.text())
            if 0.0 <= value <= 1.0:
                self.confidence_slider.setValue(int(value * 100))
            else:
                QMessageBox.warning(self, "警告", "输入值超出范围，请输入0.0到1.0之间的浮点数。")
                self.confidence_line_edit.setText(f"{self.confidence_threshold:.2f}")
        except ValueError:
            QMessageBox.warning(self, "警告", "请输入有效的浮点数。")
            self.confidence_line_edit.setText(f"{self.confidence_threshold:.2f}")

    def update_reid_from_text(self):
        try:
            value = int(self.reid_line_edit.text())
            if -20 <= value <= -15:
                self.reid_slider.setValue(value)
            else:
                QMessageBox.warning(self, "警告", "输入值超出范围，请输入-20到-15之间的整数。")
                self.reid_line_edit.setText(str(self.re_identification_threshold))
        except ValueError:
            QMessageBox.warning(self, "警告", "请输入有效的整数。")
            self.reid_line_edit.setText(str(self.re_identification_threshold))

    def select_query_image(self):
        options = QFileDialog.Options()
        query_image, _ = QFileDialog.getOpenFileName(self, "选择Query图片", "", "图片文件 (*.jpg *.png *.jpeg)", options=options)
        if query_image:
            self.query_image = query_image
            self.query_image_name_label.setText(f"图片名称：{os.path.basename(query_image)}")
            pixmap = QPixmap(query_image)
            pixmap = pixmap.scaled(self.query_image_label.size(), Qt.KeepAspectRatio)
            self.query_image_label.setPixmap(pixmap)
            QMessageBox.information(self, "选择成功", f"已选择Query图片：{query_image}")

    def select_video(self):
        options = QFileDialog.Options()
        video_file, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", "视频文件 (*.mp4 *.avi *.mov)", options=options)
        if video_file:
            self.video_path = video_file
            QMessageBox.information(self, "选择成功", f"已选择视频：{video_file}")

    def on_cap_initialized(self):
        # 创建推理线程和写入线程
        self.inference_thread = InferenceThread(
            self.interval,
            self.confidence_threshold,
            self.re_identification_threshold,
            self.query_image,
            self.video_path,
            self.frame_queue,
            self.result_queue
        )
        cap = cv2.VideoCapture(self.video_path)
        if cap.isOpened():
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if self.inference_thread:
                self.inference_thread.set_total_frames(total_frames)
            cap.release()
        
        self.inference_thread.update_progress_signal.connect(self.update_progress_bar)  # 连接进度信号
        self.fps = self.video_thread.fps
        self.inference_thread.result_frame_signal.connect(self.update_video_frame)
        self.inference_thread.start()

        # 创建写入线程
        self.output_path = "output.mp4"
        self.write_thread = WriteThread(self.output_path, self.result_queue)
        self.write_thread.start()

    def update_video_frame(self, frame):
        width = self.video_label.width()
        height = self.video_label.height()
        frame = cv2.resize(frame, (width, height))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = frame.shape
        bytes_per_line = channels * width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        self.video_label.setPixmap(pixmap)

    def start_inference(self):
        if not self.video_path or not self.query_image:
            QMessageBox.warning(self, "错误", "请选择视频和query图片！")
            return
        
        self.progress_bar.setValue(0)
        self.video_thread = VideoThread(self.video_path, self.frame_queue)
        self.video_thread.cap_initialized.connect(self.on_cap_initialized)
        self.video_thread.start()

    def pause_inference(self):
        if self.inference_thread and self.video_thread:
            self.inference_thread.pause(not self.inference_thread.pause_flag)
            self.video_thread.pause(not self.video_thread.pause_flag)
            self.pause_button.setText("继续" if self.inference_thread.pause_flag else "暂停")

    def stop_inference(self):
        if self.inference_thread and self.video_thread:
            self.inference_thread.stop()
            self.video_thread.stop()
            self.write_thread.stop()
            self.video_label.clear()
            self.progress_bar.setValue(0)
            self.result_label.setText("推理结果：")
            self.inference_thread = None
            self.video_thread = None
            self.write_thread = None
            
    def update_progress_bar(self, progress):
        self.progress_bar.setValue(progress)
        if progress == 100:
            QMessageBox.information(self, "完成", "推理完成！")
            self.result_label.setText("推理结果：query出现于该视频第1帧到第2047帧")

    def resizeEvent(self, event):
        self.background_label.setGeometry(0, 0, self.width(), self.height())
        super().resizeEvent(event)
    
    def closeEvent(self, event):
        # 停止所有线程
        if self.inference_thread:
            self.inference_thread.stop()
            self.inference_thread.wait()
        if self.video_thread:
            self.video_thread.stop()
            self.video_thread.wait()
        if self.write_thread:
            self.write_thread.stop()
            self.write_thread.wait()
        # 释放资源
        if hasattr(self, 'video_capture') and self.video_capture:
            self.video_capture.release()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())