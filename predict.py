"""
推理脚本 predict.py

功能概述：
- 从 `data/test_in/` 读取输入图片；
- 使用 YOLOX 产生舌体的框提示（Prompt）；
- 使用 Segment Anything (SAM) 根据图像特征与提示生成分割掩膜；
- 将分割边缘与半透明掩膜叠加到原图，并保存到 `data/test_out/`。

前置条件：
- 预训练权重放在 `pretrained_model/tonguesam.pth`；
- 根据环境自动选择 `cuda` / `mps` / `cpu` 设备（可手动修改）。
"""

from PIL import ImageDraw, Image
import numpy as np
import matplotlib.pyplot as plt
import os
from skimage import io
join = os.path.join
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import monai
from segment_anything import SamPredictor, sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from utils.SurfaceDice import compute_dice_coefficient
import cv2
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, jaccard_score
# 固定随机种子，提升可复现性
torch.manual_seed(2023)
np.random.seed(2023)
from skimage import io
from  utils_metrics import *
from skimage import transform, io, segmentation
from segment.yolox import YOLOX
import random
import warnings

# 忽略不影响推理过程的用户级别警告，保持输出简洁
warnings.filterwarnings("ignore", category=UserWarning)
#########################################################################################################
ts_img_path = './data/test_in/'             # 测试输入图片目录
model_type = 'vit_b'                        # SAM 主干类型（例如 vit_b）
checkpoint = './pretrained_model/tonguesam.pth'  # SAM 权重路径
import torch

# 自动选择设备：优先 CUDA > MPS（Apple Silicon）> CPU
device = (
    'cuda' if torch.cuda.is_available() else (
        'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'
    )
)
path_out='./data/test_out/'                 # 推理结果输出目录
# 初始化 YOLOX 作为提示生成器（产生舌体检测框），并显式指定设备
segment = YOLOX(device=device, cuda=(device == 'cuda'))
##############################################################################################################
def get_bbox_from_mask(mask):
    """根据二值掩膜计算外接框（带少量随机扰动以增强稳健性）。"""
    y_indices, x_indices = np.where(mask > 0)
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    # add perturbation to bounding box coordinates
    H, W = mask.shape
    x_min = max(0, x_min - np.random.randint(0, 20))
    x_max = min(W, x_max + np.random.randint(0, 20))
    y_min = max(0, y_min - np.random.randint(0, 20))
    y_max = min(H, y_max + np.random.randint(0, 20))

    return np.array([x_min, y_min, x_max, y_max])
def show_mask(mask, ax, random_color=False):
    """在 matplotlib 轴上叠加半透明掩膜可视化。"""
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([251/255, 252/255, 30/255, 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_box(box, ax):
    """在 matplotlib 轴上绘制提示框。"""
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='blue', facecolor=(0,0,0,0), lw=2))
best_iou=0
test_names = sorted(os.listdir(ts_img_path))

# 加载 SAM 模型并放置到选择的 device 上
sam_model = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
#################################
# prune_threshold =0.005
# for param in sam_model.image_encoder.parameters():    
#     param.data[torch.abs(param.data) < prune_threshold] = 0
sam_model.eval()
#################################
val_gts=[]
val_preds=[]
for f in os.listdir(ts_img_path):
    # 遍历测试目录中的每张图片，逐张进行推理
    with torch.no_grad():
        image_data = io.imread(join(ts_img_path, f))  # 读取图像 (H, W, C)
    
        # 统一处理为 RGB 三通道：去掉 Alpha 或将灰度复制为 3 通道
        if image_data.shape[-1] > 3 and len(image_data.shape) == 3:
            image_data = image_data[:, :, :3]
        if len(image_data.shape) == 2:
            image_data = np.repeat(image_data[:, :, None], 3, axis=-1)
        
        # 百分位截断 + 归一化到 [0,255]，并缩放到 400x400 以匹配后续流程
        lower_bound, upper_bound = np.percentile(image_data, 0.5), np.percentile(image_data, 99.5)
        image_data_pre = np.clip(image_data, lower_bound, upper_bound)
        image_data_pre = (image_data_pre - np.min(image_data_pre)) / (np.max(image_data_pre) - np.min(image_data_pre)) * 255.0
        image_data_pre[image_data == 0] = 0
        image_data_pre = transform.resize(image_data_pre, (400, 400), order=3, preserve_range=True, mode='constant', anti_aliasing=True)
        image_data_pre = np.uint8(image_data_pre)
        
        H, W, _ = image_data_pre.shape
        # SAM 预处理（按长边缩放 + 标准化），并提取图像特征（embedding）
        sam_transform = ResizeLongestSide(sam_model.image_encoder.img_size)
        resize_img = sam_transform.apply_image(image_data_pre)
        resize_img_tensor = torch.as_tensor(resize_img.transpose(2, 0, 1)).to(device)
        input_image = sam_model.preprocess(resize_img_tensor[None, :, :, :])
        ts_img_embedding = sam_model.image_encoder(input_image)

        img = image_data_pre
        # 使用 YOLOX 产生舌体检测框作为 SAM 的提示（可能为 None）
        boxes = segment.get_prompt(img)
                
        if boxes is not None:
            # 将 400x400 尺度下的框映射到 SAM 编码器输入尺度
            sam_trans = ResizeLongestSide(sam_model.image_encoder.img_size)
            box = sam_trans.apply_boxes(boxes, (400,400))
            box_torch = torch.as_tensor(box, dtype=torch.float, device=device)
        else:            
            box_torch = None  # 无提示框时，SAM 仅依赖全局先验
        sparse_embeddings, dense_embeddings = sam_model.prompt_encoder(
            points=None,
            boxes=box_torch,
            masks=None,
        )
        
        # 使用 Mask Decoder 结合图像特征与提示，生成分割概率图
        medsam_seg_prob, _ = sam_model.mask_decoder(
            image_embeddings=ts_img_embedding.to(device),
            image_pe=sam_model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )                        
        medsam_seg_prob = medsam_seg_prob.cpu().detach().numpy().squeeze()
        medsam_seg = (medsam_seg_prob > 0.5).astype(np.uint8)  # 概率图阈值化为二值掩膜
        
        # 统一尺寸为 400x400（稳妥起见再次 resize）
        medsam_seg = cv2.resize(medsam_seg, (400, 400))
        
        
        # 计算边缘并绘制到原图（红色），便于直观看到轮廓
        pred = cv2.Canny(cv2.resize((medsam_seg != 0).astype(np.uint8) * 255, (400, 400)), 100, 200)
        
        for i in range(pred.shape[0]):
            for j in range(pred.shape[1]):
                if pred[i, j] != 0:
                    img[max(i - 1, 0):min(i + 2, 400), max(j - 1, 0):min(j + 2, 400), :] = [0, 0, 255]

        image1 = Image.fromarray(medsam_seg)
        image2 = Image.fromarray(img)

        image1 = image1.resize(image2.size).convert("RGBA")
        image2 = image2.convert("RGBA")
        data1 = image1.getdata()

        # 为掩膜像素填充半透明蓝色（RGBA=(0,0,128,96)）
        new_image = Image.new("RGBA", image2.size)
        new_data = [(0, 0, 128, 96) if pixel1[0] != 0 else (0, 0, 0, 0) for pixel1 in data1]

        new_image.putdata(new_data)
        if boxes is not None:              
            # 绘制 YOLOX 提示框（绿色）
            draw = ImageDraw.Draw(image2)
            draw.rectangle([boxes[0],boxes[1],boxes[2],boxes[3]],fill=None, outline=(0, 255, 0), width=5)
        image2.paste(new_image, (0, 0), mask=new_image)
        # 保存结果到输出目录，扩展名改为 .png
        image2.save(path_out + f.split('.')[0] + '.png')
        print(f)
        
