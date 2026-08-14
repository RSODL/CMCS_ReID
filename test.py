#!/usr/bin/env python
# -*- coding: utf-8 -*-
import sys
import time
import cv2
import acl
from acllite.videocapture import VideoCapture
import acllite.constants as const

# 初始化 ACL（如果你的主程序已初始化，这里可省略，但为了独立测试加上）
acl.init()
acl.rt.set_device(0)

video_path = "videos/ther_1.h264"   # 你刚转换的文件

cap = VideoCapture(video_path)


print(f"宽:{cap.get_width()}, 高:{cap.get_height()}, FPS:{cap.get_fps()}, 总帧数:{cap.get_total_frames()}")

frame_count = 0
while True:
    ret, yuv_frame = cap.read(no_wait=False)   # 阻塞读取
    if ret != const.SUCCESS or yuv_frame is None:
        break
    # 转为 BGR 显示
    bgr = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2BGR_NV12)
    cv2.imshow("DVPP Decode", bgr)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    frame_count += 1

cap.destroy()
cv2.destroyAllWindows()
acl.rt.reset_device(0)
acl.finalize()
print(f"共解码 {frame_count} 帧")