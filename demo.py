import cv2
import numpy as np
from base_model import Model
# from utils_det import letterbox, scale_coords, postprocess, draw_boxes,save_img,generate_sub_Img
from utils_reid import classify_mode,fliplr#,preprocess_image, search_top, visualize_results
# from utils_track import AdaptiveTracker,AsyncVideoWriter
from src_control import init_acl, deinit_acl
import os
import tqdm
from PIL import Image
import torch
import json
from test2 import infer_iter,AutoReID,YoloV11,Reid

if __name__ == '__main__':
    DEVICE_ID = 0  # 设置运行设备

    video_input_path = 'videos/'  # 输入视频路径
    output_video_path = 'video_output/'  # 输出视频路径

    interval = 5  # 批量大小
    conf_threshold=0.3
    reid_threshold=-15
    file_list=os.listdir(video_input_path)
    os.makedirs(output_video_path,exist_ok=True)
    #os.makedirs(output_image_path,exist_ok=True)

    gallery_dir = 'images'  
    query_dir= 'query'  

    context = init_acl(DEVICE_ID)  # 初始化acl相关资源
    query_vis,query_IR=classify_mode(query_dir)# 区分数据类型
    # gallery_vis,gallery_IR=classify_mode(gallery_dir)
    if query_vis !=[]:
        for file_name in file_list:#遍历不同的视频
            input_video=os.path.join(video_input_path,file_name)
            output_video=os.path.join(output_video_path,file_name)
            infer_iter(input_video,output_video,file_name,query_vis[0],interval,conf_threshold,reid_threshold,'vis')#逐视频跟踪
    if query_IR !=[]:
        for file_name in file_list:#遍历不同的视频
            input_video=os.path.join(video_input_path,file_name)
            output_video=os.path.join(output_video_path,file_name)
            infer_iter(input_video,output_video,file_name,query_IR[0],interval,conf_threshold,reid_threshold,'ther')#逐视频跟踪
    deinit_acl(context, 0)  # acl 去初始化
    print("Video processing completed. Output saved to", output_video_path)