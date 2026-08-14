import os
from turtle import distance
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import cv2

def classify_mode(dirs):
    vis, IR = [], []
    for dir in os.listdir(dirs):
        if 'vis' in dir:
            vis.append(os.path.join(dirs, dir))
        elif 'ther' in dir:
            IR.append(os.path.join(dirs, dir))
        else:
            print('Error: invalid test mode')
            exit()
    return vis,IR


def fliplr(img):# 水平翻转图像
    '''flip horizontal'''
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def preprocess_image(img):
    """单张图像预处理"""
    transform = transforms.Compose([
            transforms.Resize((144 , 384)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    return transform(img).unsqueeze(0)  # 增加batch维度


def search_top(query_feat1 ,query_feat2,query_feat3,query_feat4,query_feat5,query_feat6,
               gall_feat1,gall_feat2,gall_feat3,gall_feat4,gall_feat5,gall_feat6,
               query_paths,gallery_paths,topk=1,reid_threshold=-15):
    """计算相似度/距离，选择topk个最相似的"""
    gall_feats = [gall_feat1.T, gall_feat2.T, gall_feat3.T, gall_feat4.T, gall_feat5.T, gall_feat6.T]

    # 计算每个query_feat与所有gallery_feat的距离矩阵
    distmat_list = []
    query_feats = [query_feat1, query_feat2, query_feat3, query_feat4, query_feat5, query_feat6]

    # 合并6个特征矩阵的相似度
    for i in range(6):
        distmat_list.append(np.matmul(query_feats[i], gall_feats[i]))

    # 合并所有的distmat矩阵
    distmat7 = np.sum(distmat_list, axis=0)  # distmat1 + distmat2 + ... + distmat6
    # distmat8 = a * (distmat1 + distmat3 + distmat5) + (1 - a) * (distmat2 + distmat4 + distmat6)
    # 计算最终的距离矩阵（负值为相似度）
    distmat = -distmat7

    # 获取Top-K结果
    results = analyse_results(distmat, query_paths, gallery_paths, topk, reid_threshold)

    return results 

def analyse_results(distmat, query_paths, gallery_paths, topk=1, threshold=-15):
    """带阈值过滤的检索结果分析"""
    num_q, num_g = distmat.shape
    if num_g < topk:
        topk = num_g
        # print("Note: number of gallery samples is quite small, got {}".format(num_g))
        return []
    #indices = np.argsort(distmat, axis=1)
    # 1. 提取每个 query 的 top-k 匹配索引（形状: num_q × topk）
    #topk_indices = indices[:, :topk]  # 每行为一个 query 的 top-k 索引
    # 2. 将索引映射到路径，生成结果列表
    results = []
    for q_idx in range(num_q):
        query_path = query_paths[q_idx]
        
        # 获取排序后的索引和对应距离值
        sorted_indices = np.argsort(distmat[q_idx])
        sorted_distances = distmat[q_idx][sorted_indices]
        
        # 应用阈值过滤
        valid_mask = sorted_distances <= threshold if threshold is not None else [True]*num_g
        valid_indices = sorted_indices[valid_mask][:topk]  # 双重限制：阈值+topk
        
        # 生成匹配结果
        gallery_matches = [
            gallery_paths[g_idx] 
            for g_idx in valid_indices
            if g_idx < len(gallery_paths)  # 防止索引越界
        ]
        
        results.append({
            "query": query_path,
            "matches": gallery_matches,
            "matched_distances": sorted_distances[valid_mask][:topk].tolist()  # 可选：记录距离值
        })
    return results


def visualize_results(results, save_dir="./vis_results"):
    """可视化检索结果，每个 query 保存为单独图像"""
    os.makedirs(save_dir, exist_ok=True)  # 创建保存目录

    for result in results:
        query_path = result['query']
        matches = result['matches']
        num_matches = len(matches)
        

        # 创建新画布（宽度自适应，高度固定）
        fig = plt.figure(figsize=(2 * (num_matches + 1), 4))
        plt.suptitle("Query: " + os.path.basename(query_path), y=1.05)

        # 显示查询图像（左侧第一个子图）
        ax = plt.subplot(1, num_matches + 1, 1)
        ax.imshow(Image.open(query_path))
        ax.set_title("Query", fontsize=8)
        ax.axis('off')

        # 显示匹配的图库图像（后续子图）
        for i, match_path in enumerate(matches, start=2):
            ax = plt.subplot(1, num_matches + 1, i)
            ax.imshow(Image.open(match_path))
            ax.set_title(os.path.basename(match_path), fontsize=6)  # 仅显示文件名
            ax.axis('off')

        # 调整布局并保存
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"result_{os.path.basename(query_path)}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close(fig)  # 关闭当前画布，避免内存泄漏