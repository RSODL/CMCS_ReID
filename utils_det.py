import numpy as np
import cv2
import torch
import os


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True):
    # Get current image shape
    h, w = img.shape[:2]  # height, width

    # If new_shape is a single integer, convert to tuple
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / h, new_shape[1] / w)
    if not scaleup:  # Only scale down, do not scale up (for better test mAP)
        r = min(r, 1.0)

    # New image dimensions after applying scale ratio
    new_w, new_h = int(w * r), int(h * r)

    # Calculate padding
    dw, dh = new_shape[1] - new_w, new_shape[0] - new_h
    if auto:  # Minimum rectangle
        dw, dh = np.mod(dw, 64), np.mod(dh, 64)
    elif scaleFill:  # Stretch to fill the new shape
        dw, dh = 0.0, 0.0
        new_w, new_h = new_shape[1], new_shape[0]  # Set to exactly new_shape dimensions
        r = new_shape[1] / w, new_shape[0] / h  # Adjust the scale ratio to the full stretch

    # Divide padding equally on both sides
    dw /= 2
    dh /= 2

    # Resize image if necessary
    if (new_w, new_h) != (w, h):  # Only resize if the size changes
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Apply padding (adding borders)
    top, bottom = int(dh), int(dh + 0.5)
    left, right = int(dw), int(dw + 0.5)
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return img, (r, r), (dw, dh)


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    if ratio_pad is None:  # calculate from img0_shape
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def clip_coords(boxes, shape):
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    if isinstance(boxes, torch.Tensor):  # faster individually
        boxes[:, [0, 2]].clamp_(0, shape[1])  # Clamp x1, x2
        boxes[:, [1, 3]].clamp_(0, shape[0])  # Clamp y1, y2
    else:  # np.array (faster grouped)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])  # x1, x2
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])  # y1, y2


def postprocess(output, confidence_threshold=0.5, iou_threshold=0.4):
    # output shape: (6, 8400)
    #output = output.squeeze(0)  # (84, 8400)

    boxes = output[:4, :].T  # (4, 8400)
    class_scores = output[4:, :].T  # (2, 8400)
    # 转置为 (8400, 4) 和 (8400, 2)

    # 初始化结果列表
    valid_indices = np.max(class_scores, axis=1) >= confidence_threshold
    boxes = boxes[valid_indices]
    class_scores = class_scores[valid_indices]
    
    # 获取每个边界框的类别和置信度
    class_ids = np.argmax(class_scores, axis=1)
    scores = np.max(class_scores, axis=1)
    # 转换边界框格式为 x1, y1, x2, y2
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    converted_boxes = np.stack([x1, y1, x2, y2], axis=1)
    
    # 构建结果数组
    results = np.hstack((converted_boxes, scores[:, np.newaxis], class_ids[:, np.newaxis]))

    # 应用非极大值抑制（NMS）
    nms_results = []
    unique_class_ids = np.unique(class_ids)
    for class_id in unique_class_ids:
        class_indices = np.where(class_ids == class_id)[0]
        class_boxes = converted_boxes[class_indices]
        class_scores = scores[class_indices]
        
        # 按置信度分数排序
        sorted_indices = np.argsort(class_scores)[::-1]
        class_boxes = class_boxes[sorted_indices]
        class_scores = class_scores[sorted_indices]
        class_indices = class_indices[sorted_indices]
    
        keep = []
        while len(class_boxes) > 0:
            current_idx = 0
            keep.append(class_indices[current_idx])
            # 计算当前框与其他框的 IoU
            ious = calculate_iou(class_boxes[current_idx], class_boxes[1:])
            
            # 移除 IoU 超过阈值的框
            mask = ious < iou_threshold
            class_boxes = class_boxes[1:][mask]
            class_scores = class_scores[1:][mask]
            class_indices = class_indices[1:][mask]
        
        # 保留 NMS 后的结果
        nms_results.append(results[keep])
    
    # 合并所有类别的结果
    nms_results = np.vstack(nms_results) if nms_results else np.array([])
    return nms_results
    
    
    
   


def non_max_suppression(boxes, scores, iou_threshold):
    """
    非极大值抑制（NMS）实现
    :param boxes: numpy数组，形状为 (N, 4)，每个边界框的格式为 (x1, y1, x2, y2)
    :param scores: numpy数组，形状为 (N,)
    :param iou_threshold: IoU阈值
    :return: 保留的边界框索引
    """
    if len(boxes) == 0:
        return []

    # 按置信度分数排序
    indices = np.argsort(scores)[::-1]
    keep = []

    while len(indices) > 0:
        # 选择当前置信度最高的框
        current_idx = indices[0]
        keep.append(current_idx)

        # 计算当前框与其他框的IoU
        ious = calculate_iou(boxes[current_idx], boxes[indices[1:]])

        # 移除IoU超过阈值的框
        indices = indices[1:][ious < iou_threshold]

    return keep


def calculate_iou(box1, boxes):
    """
    计算一个框与多个框的IoU
    :param box1: 单个框，格式为 (x1, y1, x2, y2)
    :param boxes: 多个框，形状为 (N, 4)，每个框的格式为 (x1, y1, x2, y2)
    :return: IoU数组，形状为 (N,)
    """
    # 计算交集区域
    x1 = np.maximum(box1[0], boxes[:, 0])
    y1 = np.maximum(box1[1], boxes[:, 1])
    x2 = np.minimum(box1[2], boxes[:, 2])
    y2 = np.minimum(box1[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    # 计算并集区域
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area1 + area2 - intersection

    # 计算IoU
    iou = intersection / union
    return iou

def draw_boxes(boxes,confidences_list,class_id_List,img, color=(0, 255, 0), thickness=2, class_names=None):
    """
    在图像上绘制边界框
    :param img: 图像
    :param boxes: np.array:边界框数组，每个边界框的格式为 (x1, y1,x2, y2)
    :param confidences_list: 置信度列表
    :param class_id_List: 类别ID列表
    :param class_names: 类别名称字典
    :param color: 边界框颜色
    :param thickness: 边界框粗细
    :return: 绘制后的图像
    """
    # 遍历每个检测结果
    for i, (box, confidence, class_id) in enumerate(zip(boxes, confidences_list, class_id_List)):
        # 转换坐标格式
        x1, y1, x2, y2 = map(int, box)

        # 绘制边界框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        # 准备标签文本
        class_name = class_names.get(class_id, str(class_id)) if class_names else str(class_id)
        label = f"{class_name} {confidence:.2f}"

        # 计算文本尺寸
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

        # 文字背景位置
        text_bg_y = max(y1 - th - 5, 0)  # 防止超出图像顶部

        # 绘制文字背景
        cv2.rectangle(img,
                      (x1, text_bg_y),
                      (x1 + tw, y1),
                      color, -1)

        # 绘制文字
        cv2.putText(img, label,
                    (x1, text_bg_y + th),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1)

    return img


def generate_sub_Img(img,boxes,video_name,frame):
    '''
    :param img: 图像
    :param boxes: np.array:边界框数组，每个边界框的格式为 (x1, y1,x2, y2)
    :param video_name:视频对应数据，每个视频得到的图像都保存在对应的同名子文件夹下
    :frame:当前图片的帧数
    '''
    # 获取视频名称的基础部分
    base_video_name = video_name.split('.')[0]

    # 预先构建返回的数据结构
    person_list = []

    # 遍历每个边界框，裁剪相应区域
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)

        # 裁剪图像
        cropped_img = img[y1:y2, x1:x2]

        # 生成文件名
        img_name = f"{base_video_name}_{x1}_{y1}_{x2}_{y2}_F{frame}.jpg"

        # 构建返回字典
        person_list.append({
            "video_name": video_name,
            "image_name": img_name,
            "img": cropped_img,
        })
    return person_list


def save_img(img,boxes,img_dir,video_name,frame):
    '''
    :param img: 图像
    :param boxes: np.array:边界框数组，每个边界框的格式为 (x1, y1,x2, y2)
    :param img_dir:图像保存路径
    :param video_name:视频对应数据，每个视频得到的图像都保存在对应的同名子文件夹下
    :frame:当前图片的帧数
    '''
    # 创建以视频名为名的子文件夹
    video_dir = os.path.join(img_dir, video_name.split('.')[0])
    if not os.path.exists(video_dir):
        os.makedirs(video_dir)
    
    # 遍历每个边界框并保存对应的图像
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        # 裁剪图像
        cropped_img = img[y1:y2, x1:x2]
        # 生成文件名
        img_name = f"{video_name.split('.')[0]}_{x1}_{y1}_{x2}_{y2}_F{frame}.jpg"
        img_path = os.path.join(video_dir, img_name)
        # 保存图像
        cv2.imwrite(img_path, cropped_img)








