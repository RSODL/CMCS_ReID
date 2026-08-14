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
import time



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
            
        del outputs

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
        del feat_all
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
                tb=time.time()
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
                tc=time.time()
                #print(f'{tc-tb}秒预处理+推理')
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


    def infer_iter_video(self,video_path,output_video,det_model,file_name,query_dir,query_mode='vis'):#推理
        # 打开视频文件
        if query_mode == 'vis':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model1.infer(query_dir,'vis',cross=False)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model2.infer(query_dir,'vis',cross=True)
        elif query_mode == 'ther':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model3.infer(query_dir,'ther',cross=True)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model4.infer(query_dir,'ther',cross=False)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video.")
            exit()
        track_save={}
        time_all=0
        state_tracker={}
        for img_name in os.listdir(query_dir):
            tracker = AdaptiveTracker()#跟踪器初始化，单query跟踪
            track_save[img_name]=tracker
            state_tracker[img_name]=False
        # 获取视频属性
        frame_width = 640#int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = 480#int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(file_name,'  frame_width, frame_height:',(frame_width, frame_height))
        # 创建视频写入对象
        async_writer = AsyncVideoWriter(output_video, (frame_width, frame_height), fps)
        results_all=[]#重识别结果存放
        # 逐帧读取并批量处理
        frame_count = 0
        batch_frames = []
        distance_dict = {}
        progress_bar = tqdm.tqdm(total=total_frames, desc='Processing', unit='frame')
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame=cv2.resize(frame, (640, 480))
            #print('当前帧数：',frame_count)
            # 当达到批量大小或视频结束时进行推理
            if frame_count % interval == 0 or not ret:
               
                t1=time.time()
                # 对当前批次进行目标检测
                batch_frames.append(frame)
                processed_frames,person_list = det_model.infer(batch_frames,file_name,frame_count)
                t2=time.time()
                print(f'{t2-t1}秒用于检测，检测到{len(person_list)}个目标')
                if query_mode == 'vis':
                    if 'vis' in file_name:
                        g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='vis',cross=False)
                    elif 'ther' in file_name:
                        g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='ther',cross=True)
                elif query_mode == 'ther':
                    if 'vis' in file_name:
                        g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='vis',cross=True)
                    elif 'ther' in file_name:
                        g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='ther',cross=False)
                t7=time.time()
                results = search_top(q1, q2, q3, q4, q5, q6,g1,g2,g3,g4,g5,g6,query_paths,gallery_paths,1,self.reid_threshold)
                t4=time.time()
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
                t3=time.time()
                #print(f'{t7-t2}秒用于推理')
                # for processed_frame in processed_frames:
                #     out.write(processed_frame)
                # 清空批次
                batch_frames = []
            else:
                for query_id in state_tracker:
                    state_tracker[query_id]=False
            t5=time.time()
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
                #px, py, x1, y1, x2, y2 = tracker.get_prediction()
                #tracking = tracker.update_tracking(state_tracker[query_id])
                #if tracking and state_tracker[query_id]:
                    #cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    #cv2.putText(frame, f"Track@{frame_count}", (x1, y1 - 10),
                    #        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            t6=time.time()
            #print(f'{t6-t5}秒用于跟踪')
            async_writer.write(frame)
            # cv2.imshow('Tracking', frame)
            frame_count += 1#不可调
            progress_bar.update(1)  # 更新进度条
            
            # 可选：显示处理后的帧
            #if batch_frames:
            #    cv2.imshow('Processed Frame', batch_frames[-1])
            #    if cv2.waitKey(1) & 0xFF == ord('q'):
            #        break
        # visualize_results(results_all, save_dir='./vis_results2')  # 可视化结果
        async_writer.stop()
        with open("distance.json", "a", encoding="utf-8") as f:
            json.dump(distance_dict, f, indent=4)
        # 释放资源
        cap.release()
        progress_bar.close()  # 关闭进度条
        #cv2.destroyAllWindows()

    def infer_iter_camera(self,output_video,det_model,file_name,query_dir,query_mode='vis'):#推理
        # 打开视频文件
        #t0=time.time()
        if query_mode == 'vis':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model1.infer(query_dir,'vis',cross=False)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model2.infer(query_dir,'vis',cross=True)
        elif query_mode == 'ther':
            if 'vis' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model3.infer(query_dir,'ther',cross=True)
            elif 'ther' in file_name:
                q1,q2,q3,q4,q5,q6,query_paths=self.reid_model4.infer(query_dir,'ther',cross=False)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not find camera.")
            exit()
        track_save={}
        time_all=0
        state_tracker={}
        for img_name in os.listdir(query_dir):
            tracker = AdaptiveTracker()#跟踪器初始化，单query跟踪
            track_save[img_name]=tracker
            state_tracker[img_name]=False
        # 获取视频属性
        #t1=time.time()
        #print(f'{t1-t0}秒提取query特征并初始化跟踪器')
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(file_name,'  frame_width, frame_height:',(frame_width, frame_height))
        # 创建视频写入对象
        async_writer = AsyncVideoWriter(output_video, (frame_width, frame_height), fps)
        # fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 输出视频编码格式
        #out = cv2.VideoWriter(output_video, fourcc, fps, (frame_width, frame_height))
        results_all=[]#重识别结果存放
        # 逐帧读取并批量处理
        frame_count = 0
        batch_frames = []
        distance_dict = {}
    
        try:
            while(cap.isOpened()):  # 在摄像头打开的情况下循环执行
                ret, frame = cap.read()  # 此处 frame 为 bgr 格式图片
                if not ret:
                    break

                #t1=time.time()

                # 当达到批量大小或视频结束时进行推理
                if frame_count % interval == 0 or not ret:
                    #print("FPS:",interval/(t1-t2))
                    # 对当前批次进行目标检测
                    t2=time.time()
                    batch_frames.append(frame)
                    processed_frames,person_list = det_model.infer(batch_frames,file_name,frame_count)
                    t3=time.time()
                    print(f'{t3-t2}秒完成一次检测')
                    if query_mode == 'vis':
                        if 'vis' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='vis',cross=False)
                        elif 'ther' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='ther',cross=True)
                    elif query_mode == 'ther':
                        if 'vis' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='vis',cross=True)
                        elif 'ther' in file_name:
                            g1,g2,g3,g4,g5,g6,gallery_paths=autoreid.search_mode_frame(person_list,mode='ther',cross=False)
                    results = search_top(q1, q2, q3, q4, q5, q6,g1,g2,g3,g4,g5,g6,query_paths,gallery_paths,1,reid_threshold)
                    #t4=time.time()
                    #print(f'{t4-t3}秒完成一次重识别')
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
                            state_tracker[query_id]=False    
                        results_all += results if results is not [] else []
                    #t5=time.time()
                    #print(f'{t5-t4}秒完成重识别后处理')
                    #print(f'{t5-t2}秒完成检测，重识别流程')
                    # for processed_frame in processed_frames:
                    #     out.write(processed_frame)
                    # 清空批次
                    batch_frames = []
                else:
                    for query_id in state_tracker:
                        state_tracker[query_id]=False 
                #t6=time.time()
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
                #cv2.putText(frame,f"FPS:{fps:.2f}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                #t7=time.time()
                #print(f'{t7-t6}秒完成跟踪')
                async_writer.write(frame)
                cv2.imshow('Tracking', frame)
                frame_count += 1#不可调
                #t8=time.time()
                #print(f'{t8-t6}秒跟踪并写入视频')    

                # 可选：显示处理后的帧
                #if batch_frames:
                #    cv2.imshow('Tracking Frame', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                # visualize_results(results_all, save_dir='./vis_results2')  # 可视化结果
        except KeyboardInterrupt:
            # 释放资源
            cap.release()
            async_writer.stop()
        finally:
            cap.release()
            async_writer.stop()

if __name__ == '__main__':
    DEVICE_ID = 0  # 设置运行设备
    
    trained_model1_det_path = 'det_model/det_vis.om'  # 模型路径
    trained_model2_det_path = 'det_model/ther_demo.om'  # 模型路径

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
    
    mode='video'
    gallery_dir = 'images'  
    query_dir= 'query'  

    context = init_acl(DEVICE_ID)  # 初始化acl相关资源
    det_model1 = YoloV11(model_path=trained_model1_det_path)  # 初始化检测模型
    det_model2 = YoloV11(model_path=trained_model2_det_path)
    autoreid = AutoReID(trained_model1_reid_path, trained_model2_reid_path, trained_model3_reid_path, trained_model4_reid_path,  reid_threshold)
    query_vis,query_IR=classify_mode(query_dir)# 区分数据类型
    # gallery_vis,gallery_IR=classify_mode(gallery_dir)
    if mode=='video':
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
                autoreid.infer_iter_video(input_video,output_video,det_model,file_name,query_vis[0],'vis')#逐视频跟踪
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
                autoreid.infer_iter_video(input_video,output_video,det_model,file_name,query_IR[0],'ther')#逐视频跟踪
    elif mode=='camera':
        file_name='vis_camera.mp4'# 摄像头类型：可见光摄像头
        if query_vis !=[]:
            output_video=os.path.join(output_video_path,file_name)
            if 'vis' in file_name:
                det_model=det_model1
            elif 'ther' in file_name:
                det_model=det_model2
            else:
                det_model=None
            autoreid.infer_iter_camera(output_video,det_model,file_name,query_vis[0],'vis')#逐视频跟踪
        if query_IR !=[]:
            output_video=os.path.join(output_video_path,file_name)
            if 'vis' in file_name:
                det_model=det_model1
            elif 'ther' in file_name:
                det_model=det_model2
            else:
                det_model=None
            autoreid.infer_iter_camera(output_video,det_model,file_name,query_IR[0],'ther')#逐视频跟踪
    # print('Start visilize...')
    # 打印结果
    # visualize_results(results_all, save_dir='./vis_results2')  # 可视化结果
    # 释放相关资源
    det_model1.release()  # 释放 acl 模型相关资源
    det_model2.release()
    autoreid.release()
    deinit_acl(context, 0)  # acl 去初始化
    print("Video processing completed. Output saved to", output_video_path)