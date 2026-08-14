import cv2
import numpy as np
from base_model import Model
from utils_det import letterbox, scale_coords, postprocess, draw_boxes,save_img,generate_sub_Img
from utils_reid import classify_mode,fliplr,preprocess_image, search_top, visualize_results
from utils_track import AdaptiveTracker,AsyncVideoWriter
from acllite.videocapture import VideoCapture
from src_control import init_acl, deinit_acl
import os
import tqdm
from PIL import Image
import torch
import json
import subprocess
import tempfile
import acllite.constants as const

def _convert_mp4_to_annexb(mp4_path):
    """
    将 MP4 文件转换为 annex-b 格式的 H.264/H.265 裸流
    返回临时文件路径，失败返回 None
    """
    try:
        import av
        container = av.open(mp4_path)
        video_stream = container.streams.video[0]
        codec_name = video_stream.codec_context.name
        container.close()
    except:
        print("无法读取视频编码，默认尝试 H.264")
        codec_name = 'h264'

    if codec_name in ('h264', 'libx264'):
        bsf = 'h264_mp4toannexb'
        fmt = 'h264'
        ext = '.h264'
    elif codec_name in ('hevc', 'libx265'):
        bsf = 'hevc_mp4toannexb'
        fmt = 'hevc'
        ext = '.hevc'
    else:
        print(f"不支持的编码格式: {codec_name}")
        return None

    temp_file = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    temp_file.close()
    output_path = temp_file.name

    cmd = [
        'ffmpeg',
        '-y',           # 覆盖输出文件
        '-nostdin',     # 禁用交互
        '-i', mp4_path,
        '-codec', 'copy',
        '-bsf', bsf,
        '-f', fmt,
        output_path
    ]

    try:
        # 重定向 stdout/stderr 到 DEVNULL，避免管道阻塞
        subprocess.run(cmd, check=True,
                       stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,
                       timeout=60)  # 60秒超时
        print(f"MP4 转 annex-b 成功: {output_path}")
        return output_path
    except subprocess.TimeoutExpired:
        print("ffmpeg 转换超时（>60秒），请检查输入文件或手动转换")
        return None
    except subprocess.CalledProcessError as e:
        print("ffmpeg 转换失败，返回码:", e.returncode)
        return None


class YoloV11(Model):
    def __init__(self, model_path):
        super().__init__(model_path)
        self.neth = 640  # 缩放的目标高度
        self.netw = 640  # 缩放的目标宽度
        self.conf_threshold = score_threshold  # 置信度阈值

    def infer(self, img_batch_bgr,file_name,frame):
        
        # 数据预处理
        processed_imgs = []
        scale_ratios = []
        pad_sizes = []
        for img in img_batch_bgr:
            img, scale_ratio, pad_size = letterbox(img, new_shape=[640, 640])
            img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, HWC to CHW
            img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
            processed_imgs.append(img)
            scale_ratios.append(scale_ratio)
            pad_sizes.append(pad_size)
        # 模型推理
        processed_imgs=np.array(processed_imgs)
        #print(processed_imgs.shape)
        outputs = self.execute([processed_imgs,])[0]  # (1, 6, 8400) tensor

        # 后处理
        batch_results,person_list = [],[]
        for i, output in enumerate(outputs):
            pred_all = postprocess(output, confidence_threshold=self.conf_threshold, iou_threshold=0.5)
            #print('当前帧检测到行人数量为：',pred_all.shape[0])

            if len(pred_all) > 0:
                pred_all_bbox = pred_all[:, :4]  # [[x1,y1,x2,y2]]
                pred_all_conf = pred_all[:, 4]  # [[conf]]
               
                if pred_all.shape[1]==6:
                  pred_all_cls = pred_all[:, 5]  # [[cls_id]]
                else:
                  pred_all_cls = [[0]*len(pred_all_conf)]

                pred_all_bbox = scale_coords([640, 640], pred_all_bbox, img_batch_bgr[i].shape, ratio_pad=(scale_ratios[i], pad_sizes[i]))
                person_list=generate_sub_Img(img_batch_bgr[i],pred_all_bbox,file_name,frame)
                # save_img(img_batch_bgr[i],pred_all_bbox,output_image_path,file_name,frame)
                img_dw = img_batch_bgr[i].copy()#draw_boxes(pred_all_bbox, pred_all_conf, pred_all_cls, img_batch_bgr[i], (0, 255, 0), 2, labels_dict)                
            else:
                img_dw = img_batch_bgr[i].copy()  # 如果没有检测到目标，直接复制原始帧
            batch_results.append(img_dw)

        return batch_results,person_list
        

class Reid(Model):
    def __init__(self, model_path):
        super().__init__(model_path)
        self.neth = 144  # 缩放的目标高度
        self.netw = 384  # 缩放的目标宽度

    def extract_features_model(self, img_tensor):
        with torch.no_grad():
            processed_ori_imgs=np.array(img_tensor)
            feat_all = self.execute([processed_ori_imgs,])
            feat,feat_att = feat_all[0],feat_all[1]
        return feat, feat_att  # 返回特征
        
    def infer(self, query_dir,query_mode,cross=True):
        q1,q2,q3,q4,q5,q6,query_paths = autoreid.search_mode(query_dir, query_mode,cross=cross)
        return q1,q2,q3,q4,q5,q6,query_paths
        

class AutoReID():
    def __init__(self, trained_model1_reid_path,trained_model2_reid_path,trained_model3_reid_path,trained_model4_reid_path, reid_threshold):
        self.reid_model1 = Reid(model_path=trained_model1_reid_path)  # 初始化重识别模型
        self.reid_model2 = Reid(model_path=trained_model2_reid_path)
        self.reid_model3 = Reid(model_path=trained_model3_reid_path)  # 初始化重识别模型
        self.reid_model4 = Reid(model_path=trained_model4_reid_path)
        self.reid_threshold = reid_threshold  # 重识别阈值

    def release(self):
        self.reid_model1.release()
        self.reid_model2.release()
        self.reid_model3.release()
        self.reid_model4.release()

    def search_mode(self,work_dir,mode='vis',cross=True):
            """跨模态，query执行检索，并提取特征"""
            # 提取查询图像特征
            pool_dim = 1024
            ptr = 0
            image_paths=[]
            num=len(os.listdir(work_dir))
            feat1 = np.zeros((num, pool_dim))
            feat2 = np.zeros((num, pool_dim))
            feat3 = np.zeros((num, pool_dim))
            feat4 = np.zeros((num, pool_dim))
            feat5 = np.zeros((num, pool_dim))
            feat6 = np.zeros((num, pool_dim))
            for idx,img_name in enumerate(os.listdir(work_dir)):
                batch_num=1
                img_path = os.path.join(work_dir, img_name)
                img = Image.open(img_path).convert('RGB')
                order_img = preprocess_image(img)
                if mode=='vis':
                    if cross==False:
                        feat_ori, feat_att_ori = self.reid_model1.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model1.extract_features_model(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model2.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model2.extract_features_model(img_tensor=fliplr(order_img))
                elif mode=='ther':
                    if cross==True:
                        feat_ori, feat_att_ori = self.reid_model3.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model3.extract_features_model(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model4.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model4.extract_features_model(img_tensor=fliplr(order_img))
                else:
                    print('mode匹配错误\n')
                feat=feat_ori+feat_trans
                feat_att=feat_att_ori+feat_att_trans
                image_paths.append(img_name)

                feat1[ptr:ptr + batch_num, :] = feat[:batch_num]
                feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num]
                feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num * 2]
                feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num * 2]
                feat5[ptr:ptr + batch_num, :] = feat[batch_num * 2:]
                feat6[ptr:ptr + batch_num, :] = feat_att[batch_num * 2:]
                ptr = ptr + batch_num

            return feat1 ,feat2,feat3,feat4,feat5,feat6,image_paths


    def search_mode_frame(self,work_list,mode='vis',cross=True):
            """跨模态，gallery执行检索，并提取特征"""
            # 提取查询图像特征
            pool_dim = 1024
            ptr = 0
            image_paths=[]
            num=len(work_list)
            feat1 = np.zeros((num, pool_dim))
            feat2 = np.zeros((num, pool_dim))
            feat3 = np.zeros((num, pool_dim))
            feat4 = np.zeros((num, pool_dim))
            feat5 = np.zeros((num, pool_dim))
            feat6 = np.zeros((num, pool_dim))
            for idx,description in enumerate(work_list):
                img = Image.fromarray(description["img"]).convert('RGB')
                batch_num=1
                img_path = description["image_name"]
                order_img = preprocess_image(img)
                if mode=='vis':
                    if cross==False:
                        feat_ori, feat_att_ori = self.reid_model1.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model1.extract_features_model(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model2.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model2.extract_features_model(img_tensor=fliplr(order_img))
                elif mode=='ther':
                    if cross==True:
                        feat_ori, feat_att_ori = self.reid_model3.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model3.extract_features_model(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model4.extract_features_model(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model4.extract_features_model(img_tensor=fliplr(order_img))
                else:
                    print('mode匹配错误\n')
                feat=feat_ori+feat_trans
                feat_att=feat_att_ori+feat_att_trans
                image_paths.append(img_path)

                feat1[ptr:ptr + batch_num, :] = feat[:batch_num]
                feat2[ptr:ptr + batch_num, :] = feat_att[:batch_num]
                feat3[ptr:ptr + batch_num, :] = feat[batch_num:batch_num * 2]
                feat4[ptr:ptr + batch_num, :] = feat_att[batch_num:batch_num * 2]
                feat5[ptr:ptr + batch_num, :] = feat[batch_num * 2:]
                feat6[ptr:ptr + batch_num, :] = feat_att[batch_num * 2:]
                ptr = ptr + batch_num

            return feat1 ,feat2,feat3,feat4,feat5,feat6,image_paths


    def infer_iter(self, video_path, output_video, det_model, file_name, query_dir, query_mode='vis'):
        """
        使用 DVPP 硬件解码处理视频文件（支持 MP4 自动转换）
        """
        # ---------- 0. MP4 自动转 annex-b ----------
        temp_h264_path = None
        need_clean = False
        if video_path.lower().endswith('.mp4'):
            temp_h264_path = _convert_mp4_to_annexb(video_path)
            if temp_h264_path is None:
                print("MP4 转换失败，退出")
                return
            actual_video_path = temp_h264_path
            need_clean = True
        else:
            actual_video_path = video_path
    
        # ---------- 1. 提取 query 特征 ----------
        if query_mode == 'vis':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths = self.reid_model1.infer(query_dir, 'vis', cross=False)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths = self.reid_model2.infer(query_dir, 'vis', cross=True)
        elif query_mode == 'ther':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths = self.reid_model3.infer(query_dir, 'ther', cross=True)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths = self.reid_model4.infer(query_dir, 'ther', cross=False)
        else:
            print("query_mode 错误")
            return
    
        # ---------- 2. 使用 DVPP VideoCapture 打开视频 ----------
        cap = VideoCapture(actual_video_path)
        
    
        frame_width = cap.get_width()
        frame_height = cap.get_height()
        fps = cap.get_fps()
        total_frames = cap.get_total_frames()
        print(file_name, '  frame_width, frame_height:', (frame_width, frame_height))
    
        # ---------- 3. 初始化跟踪器和视频写入器 ----------
        track_save = {}
        state_tracker = {}
        for img_name in os.listdir(query_dir):
            tracker = AdaptiveTracker()
            track_save[img_name] = tracker
            state_tracker[img_name] = False
    
        async_writer = AsyncVideoWriter(output_video, (frame_width, frame_height), fps)
        results_all = []
        distance_dict = {}
        frame_count = 0
        batch_frames = []
        progress_bar = tqdm.tqdm(total=total_frames, desc='Processing', unit='frame') if total_frames else None
    
        # ---------- 4. 主循环 ----------
        try:
            while True:
                ret, yuv_frame = cap.read(no_wait=False)  # 阻塞读取
                if ret != const.SUCCESS or yuv_frame is None:
                    break
    
                # YUV420SP (NV12) → BGR（模型需要 BGR）
                frame_bgr = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2BGR_NV12)
    
                # 按间隔进行批量推理
                if frame_count % interval == 0:
                    batch_frames.append(frame_bgr)
                    processed_frames, person_list = det_model.infer(batch_frames, file_name, frame_count)
    
                    # 提取 gallery 特征
                    if query_mode == 'vis':
                        if 'vis' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths = search_mode_frame(person_list, mode='vis', cross=False)
                        elif 'ther' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths = search_mode_frame(person_list, mode='ther', cross=True)
                    elif query_mode == 'ther':
                        if 'vis' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths = search_mode_frame(person_list, mode='vis', cross=True)
                        elif 'ther' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths = search_mode_frame(person_list, mode='ther', cross=False)
    
                    # 执行重识别
                    results = search_top(
                        q1, q2, q3, q4, q5, q6,
                        g1, g2, g3, g4, g5, g6,
                        query_paths, gallery_paths,
                        1, self.reid_threshold
                    )
    
                    # 更新跟踪器状态
                    for query_match in results:
                        if query_match["matches"] != []:
                            query_id = query_match["query"]
                            matches = query_match["matches"][0]
                            distance = query_match["matched_distances"]
                            distance_dict[frame_count] = distance
    
                            tracker = track_save[query_id]
                            # 解析坐标（格式：xxx_xxx_xxx_x1_y1_x2_y2.jpg）
                            axis = matches.split('.')[0].split('_')
                            x1, y1, x2, y2 = map(int, axis[-5:])
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            w, h = x2 - x1, y2 - y1
                            tracker.init_with_detection((cx, cy), (w, h))
                            state_tracker[query_id] = True
                        else:
                            for qid in state_tracker:
                                state_tracker[qid] = False
                        results_all += results if results is not [] else []
    
                    batch_frames = []
                else:
                    for qid in state_tracker:
                        state_tracker[qid] = False
    
                # ---------- 5. 执行跟踪并画框 ----------
                for qid in state_tracker:
                    tracker = track_save[qid]
                    if tracker.is_initialized:
                        prediction = tracker.get_prediction()
                        if prediction is not None:
                            px, py, x1, y1, x2, y2 = prediction
                            tracking = tracker.update_tracking(state_tracker[qid])
                            if tracking:
                                cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(frame_bgr, f"Track@{frame_count}", (x1, y1 - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    
                # 写入视频
                async_writer.write(frame_bgr)
                frame_count += 1
                if progress_bar:
                    progress_bar.update(1)
    
        except KeyboardInterrupt:
            print("用户中断")
        finally:
            # ---------- 6. 收尾 ----------
            async_writer.stop()
            with open("distance.json", "a", encoding="utf-8") as f:
                json.dump(distance_dict, f, indent=4)
    
            cap.destroy()
            if progress_bar:
                progress_bar.close()
    
            # 清理临时文件
            if need_clean and os.path.exists(actual_video_path):
                os.unlink(actual_video_path)
                print("临时 annex-b 文件已删除")
    
            print("推理完成，输出视频:", output_video)


if __name__ == '__main__':
    DEVICE_ID = 0  # 设置运行设备
    
    trained_model1_det_path = 'det_model/det_vis.om'  # 模型路径
    trained_model2_det_path = 'det_model/det_ther.om'  # 模型路径

    trained_model1_reid_path = 'reid_model/re_id_vis2vis.om'
    trained_model2_reid_path = 'reid_model/re_id_vis2ther.om'  # 模型路径
    trained_model3_reid_path = 'reid_model/re_id_ther2vis.om'  # 模型路径
    trained_model4_reid_path = 'reid_model/re_id_ther2ther.om'
    
    video_input_path = 'videos/'  # 输入视频路径
    output_video_path = 'video_output/'  # 输出视频路径
    # output_image_path = 'images/'

    interval = 5  # 批量大小
    score_threshold=0.3
    reid_threshold=-15
    file_list=os.listdir(video_input_path)
    os.makedirs(output_video_path,exist_ok=True)
    #os.makedirs(output_image_path,exist_ok=True)

    gallery_dir = 'images'  
    query_dir= 'query'  

    context = init_acl(DEVICE_ID)  # 初始化acl相关资源
    det_model1 = YoloV11(model_path=trained_model1_det_path)  # 初始化检测模型
    det_model2 = YoloV11(model_path=trained_model2_det_path)
    autoreid = AutoReID(trained_model1_reid_path, trained_model2_reid_path, trained_model3_reid_path, trained_model4_reid_path,  reid_threshold)
    query_vis,query_IR=classify_mode(query_dir)# 区分数据类型
    # gallery_vis,gallery_IR=classify_mode(gallery_dir)
    if query_vis !=[]:
        for file_name in file_list:#遍历不同的视频
            input_video=os.path.join(video_input_path,file_name)
            output_video=os.path.join(output_video_path,file_name)
            if 'vis' in file_name:
                det_model=det_model1
            elif 'ther' in file_name:
                det_model=det_model2
            else:
                det_model=None
                print('视频名称格式错误，未包含vis/ther')
            autoreid.infer_iter(input_video,output_video,det_model,file_name,query_vis[0],'vis')#逐视频跟踪
    if query_IR !=[]:
        for file_name in file_list:#遍历不同的视频
            input_video=os.path.join(video_input_path,file_name)
            if 'vis' in file_name:
                det_model=det_model1
            elif 'ther' in file_name:
                det_model=det_model2
            else:
                det_model=None
                print('视频名称格式错误，未包含vis/ther')
            output_video=os.path.join(output_video_path,file_name)
            autoreid.infer_iter(input_video,output_video,det_model,file_name,query_IR[0],'ther')#逐视频跟踪
    
    # print('Start visilize...')
    # 打印结果
    # visualize_results(results_all, save_dir='./vis_results2')  # 可视化结果
    # 释放相关资源
    det_model1.release()  # 释放 acl 模型相关资源
    det_model2.release()
    autoreid.release()
    deinit_acl(context, 0)  # acl 去初始化
    print("Video processing completed. Output saved to", output_video_path)