import cv2
import numpy as np
from base_model import Model
from utils_det import letterbox, scale_coords, postprocess, draw_boxes,save_img,generate_sub_Img
from utils_reid import classify_mode,fliplr,preprocess_image, search_top, visualize_results
from utils_track import AdaptiveTracker,AsyncVideoWriter
from src_control import init_acl, deinit_acl
import os
import tqdm
from PIL import Image
import torch
import json



class YoloV11(Model):
    def __init__(self, model_path):
        super().__init__(model_path)
        self.neth = 640  # 缩放的目标高度
        self.netw = 640  # 缩放的目标宽度
        
    def infer(self, img_batch_bgr,file_name,frame,score_threshold):
        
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
            pred_all = postprocess(output, confidence_threshold=score_threshold, iou_threshold=0.5)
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

    def infer(self, img_tensor):
        with torch.no_grad():
            processed_ori_imgs=np.array(img_tensor)
            feat_all = self.execute([processed_ori_imgs,])
            feat,feat_att = feat_all[0],feat_all[1]
        return feat, feat_att  # 返回特征
     
    
class AutoReID():
    def __init__(self,reid_threshold, score_threshold):
        trained_model1_reid_path = 'reid_model/re_id_vis2vis.om'
        trained_model2_reid_path = 'reid_model/re_id_vis2ther.om'  # 模型路径
        trained_model3_reid_path = 'reid_model/re_id_ther2vis.om'  # 模型路径
        trained_model4_reid_path = 'reid_model/re_id_ther2ther.om'
    
        self.reid_model1 = Reid(model_path=trained_model1_reid_path)  # 初始化重识别模型
        self.reid_model2 = Reid(model_path=trained_model2_reid_path)
        self.reid_model3 = Reid(model_path=trained_model3_reid_path)  # 初始化重识别模型
        self.reid_model4 = Reid(model_path=trained_model4_reid_path)
        self.reid_threshold = reid_threshold  # 重识别阈值
        self.score_threshold=score_threshold  # 检测置信度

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
                        feat_ori, feat_att_ori = self.reid_model1.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model1.infer(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model2.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model2.infer(img_tensor=fliplr(order_img))
                elif mode=='ther':
                    if cross==True:
                        feat_ori, feat_att_ori = self.reid_model3.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model3.infer(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model4.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model4.infer(img_tensor=fliplr(order_img))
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
                        feat_ori, feat_att_ori = self.reid_model1.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model1.infer(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model2.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model2.infer(img_tensor=fliplr(order_img))
                elif mode=='ther':
                    if cross==True:
                        feat_ori, feat_att_ori = self.reid_model3.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model3.infer(img_tensor=fliplr(order_img))
                    else:
                        feat_ori, feat_att_ori = self.reid_model4.infer(img_tensor=order_img)
                        feat_trans, feat_att_trans = self.reid_model4.infer(img_tensor=fliplr(order_img))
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

    def get_query_feature(self,file_name,query_dir,query_mode='vis'):
        if query_mode == 'vis':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.search_mode(query_dir,'vis',cross=False)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.search_mode(query_dir,'vis',cross=True)
        elif query_mode == 'ther':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.search_mode(query_dir,'ther',cross=True)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.search_mode(query_dir,'ther',cross=False)
        self.q1,self.q2,self.q3,self.q4,self.q5,self.q6,self.query_paths=q1,q2,q3,q4,q5,q6,query_paths

    def det_reid(self,frame,file_name,frame_count,distance_dict,track_save,state_tracker,results_all,det_model,query_mode='vis'):
        batch_frames=[]
        batch_frames.append(frame)
        processed_frames,person_list = det_model.infer(batch_frames,file_name,frame_count,self.score_threshold)
        if query_mode == 'vis':
            if 'vis' in file_name:
                g1,g2,g3,g4,g5,g6,gallery_paths=self.search_mode_frame(person_list,mode='vis',cross=False)
            elif 'ther' in file_name:
                g1,g2,g3,g4,g5,g6,gallery_paths=self.search_mode_frame(person_list,mode='ther',cross=True)
        elif query_mode == 'ther':
            if 'vis' in file_name:
                g1,g2,g3,g4,g5,g6,gallery_paths=self.search_mode_frame(person_list,mode='vis',cross=True)
            elif 'ther' in file_name:
                g1,g2,g3,g4,g5,g6,gallery_paths=self.search_mode_frame(person_list,mode='ther',cross=False)
        results = search_top(self.q1, self.q2, self.q3, self.q4, self.q5, self.q6,g1,g2,g3,g4,g5,g6,self.query_paths,gallery_paths,1,self.reid_threshold)
        for query_match in results:
            if query_match["matches"]!=[]:
                query_id,matches=query_match["query"],query_match["matches"][0]
                distance = query_match["matched_distances"]
                distance_dict[frame_count]=distance
                tracker=track_save[query_id]
                axis=matches.split('.')[0].split('_')
                x1,y1,x2,y2=int(axis[-5]),int(axis[-4]),int(axis[-3]),int(axis[-2])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                w, h = x2 - x1, y2 - y1
                    # 用检测结果初始化/更新跟踪器
                tracker.init_with_detection((cx, cy), (w, h))
                state_tracker[query_id] = True
            else:
                for query_id in state_tracker:
                    state_tracker[query_id]=False 
            results_all += results if results is not [] else []

                # for processed_frame in processed_frames:
                #     out.write(processed_frame)
                # 清空批次
        return distance_dict,track_save,state_tracker


def infer_iter(video_path,output_video,file_name,query_dir,interval,conf_threshold,reid_threshold,query_mode='vis'):#推理
    # 打开视频文件
    trained_model1_det_path = 'det_model/det_vis.om'  # 模型路径
    trained_model2_det_path = 'det_model/det_ther.om'  # 模型路径

    det_model1 = YoloV11(model_path=trained_model1_det_path)  # 初始化检测模型
    det_model2 = YoloV11(model_path=trained_model2_det_path)
    if 'vis' in file_name:
        det_model=det_model1
    elif 'ther' in file_name:
        det_model=det_model2
    else:
        det_model=None
        print('视频名称格式错误，未包含vis/ther')
    autoreid = AutoReID(reid_threshold,conf_threshold)
    autoreid.get_query_feature(file_name,query_dir,query_mode)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()
    track_save={}
    time_all=0
    state_tracker={}

    for root, _, files in os.walk(query_dir):
        for file in files:
            if file.split('.')[-1].lower() in {'jpg', 'png', 'jpeg'}:
                tracker = AdaptiveTracker()#跟踪器初始化，单query跟踪
                track_save[file]=tracker
                state_tracker[file]=False
    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(file_name,'  frame_width, frame_height:',(frame_width, frame_height))
    # 创建视频写入对象
    async_writer = AsyncVideoWriter(output_video, (frame_width, frame_height), fps)
    results_all=[]#重识别结果存放
    # 逐帧读取并批量处理

    frame_count = 0
    distance_dict = {}
    progress_bar = tqdm.tqdm(total=total_frames, desc='Processing', unit='frame')
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # 当达到批量大小或视频结束时进行推理
        if frame_count % interval == 0 or not ret:
            # 对当前批次进行目标检测
            distance_dict,track_save,state_tracker = autoreid.det_reid(frame,file_name,frame_count,distance_dict,track_save,state_tracker,results_all,det_model,query_mode)
        else:
            for query_id in state_tracker:
                state_tracker[query_id]=False
        for query_id in state_tracker:
            tracker=track_save[query_id]
            if tracker.is_initialized:  # 仅当初始化后执行
                prediction = tracker.get_prediction()
                if prediction is not None:
                    px, py, x1, y1, x2, y2 = prediction
                    tracking = tracker.update_tracking(state_tracker[query_id])
                    if tracking:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(frame, f"Track@{frame_count}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        async_writer.write(frame)
        frame_count += 1#不可调
        progress_bar.update(1)  # 更新进度条
    async_writer.stop()
    with open("distance.json", "a", encoding="utf-8") as f:
        json.dump(distance_dict, f, indent=4)
    # 释放资源
    cap.release()
    det_model1.release()  # 释放 acl 模型相关资源
    det_model2.release()
    autoreid.release()
    progress_bar.close()  # 关闭进度条
    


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