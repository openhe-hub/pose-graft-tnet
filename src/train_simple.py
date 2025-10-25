# 文件名: train.py (只使用Body Pose的精简版)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import toml
import pickle

# --- 辅助函数和ID定义 (不变) ---
NECK_ID = 1
R_SHOULDER_ID = 2
L_SHOULDER_ID = 5

def calculate_ground_truth_scales(video_body_kps, target_body_kps):
    # ... (此函数完全不变) ...
    video_body = video_body_kps.numpy() if isinstance(video_body_kps, torch.Tensor) else video_body_kps
    target_body = target_body_kps.numpy() if isinstance(target_body_kps, torch.Tensor) else target_body_kps
    dist_target_l_shoulder = np.linalg.norm(target_body[L_SHOULDER_ID] - target_body[NECK_ID])
    dist_target_r_shoulder = np.linalg.norm(target_body[R_SHOULDER_ID] - target_body[NECK_ID])
    dist_video_l_shoulder = np.linalg.norm(video_body[L_SHOULDER_ID] - video_body[NECK_ID])
    dist_video_r_shoulder = np.linalg.norm(video_body[R_SHOULDER_ID] - video_body[NECK_ID])
    scale_left = dist_target_l_shoulder / (dist_video_l_shoulder + 1e-6)
    scale_right = dist_target_r_shoulder / (dist_video_r_shoulder + 1e-6)
    return torch.tensor([scale_left, scale_right], dtype=torch.float32)

# --- 模型定义 (TNet 和 PointNetEncoder 不变) ---
class TNet(nn.Module):
    # ... (代码不变) ...
    def __init__(self, k=2):
        super(TNet, self).__init__(); self.k = k
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(k, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1)
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, k * k)
        self.bn1, self.bn2, self.bn3, self.bn4, self.bn5 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024), nn.BatchNorm1d(512), nn.BatchNorm1d(256)
    def forward(self, x):
        x = x.transpose(2, 1); x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = F.relu(self.bn3(self.conv3(x))); x = torch.max(x, 2, keepdim=True)[0]; x = x.view(-1, 1024); x = F.relu(self.bn4(self.fc1(x))); x = F.relu(self.bn5(self.fc2(x))); x = self.fc3(x)
        identity = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(x.size(0), 1); x = x + identity; x = x.view(-1, self.k, self.k); return x

class PointNetEncoder(nn.Module):
    # ... (代码不变) ...
    def __init__(self, num_points, dims=2, feature_dims=1024):
        super(PointNetEncoder, self).__init__(); self.tnet = TNet(k=dims)
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(dims, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, feature_dims, 1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(feature_dims)
    def forward(self, x):
        trans_matrix = self.tnet(x); x = torch.bmm(x, trans_matrix); x = x.transpose(2, 1); x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = self.bn3(self.conv3(x)); x = torch.max(x, 2, keepdim=True)[0]; x = x.view(x.size(0), -1); return x

# --- 修改: 简化的 HierarchicalPoseGraftingNetwork 模型 ---
class BodyPoseGraftingNetwork(nn.Module):
    """
    精简版混合模型: 只使用身体姿态作为输入来预测缩放比例。
    """
    def __init__(self, body_points=18, dims=2, feature_dims=1024):
        super(BodyPoseGraftingNetwork, self).__init__()
        
        # 编码器: 现在只有一个身体编码器
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)

        # 融合与解码模块
        # total_feature_dim 现在是 (body_feature) * 2 (ref 和 video)
        total_feature_dim = feature_dims * 2
        
        self.decoder = nn.Sequential(
            nn.Linear(total_feature_dim, 512), # 减少了中间层的大小
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 2), # 输出依然是2个scale值
        )

    def forward(self, ref_body, video_body):
        # forward 函数现在只接收身体姿态
        ref_body_feat = self.body_encoder(ref_body)
        video_body_feat = self.body_encoder(video_body)
        
        combined_feat = torch.cat([ref_body_feat, video_body_feat], dim=1)
        
        predicted_scales = self.decoder(combined_feat)
        return predicted_scales

# --- 修改: RealPoseDataset，只处理和返回身体姿态 ---
class RealPoseDataset(Dataset):
    def __init__(self, video_dir, target_dir, ref_file, model_cfg):
        # ... (__init__ 的扫描文件部分不变) ...
        self.video_dir = video_dir; self.target_dir = target_dir; self.model_cfg = model_cfg; self.frame_map = []
        video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('_kps.pkl')])
        print("正在扫描数据集并建立帧地图...");
        for filename in video_files:
            target_path = os.path.join(target_dir, filename)
            if os.path.exists(target_path):
                try:
                    with open(target_path, 'rb') as fp: data = pickle.load(fp)
                    if len(data) > 0:
                        for frame_idx in range(len(data)): self.frame_map.append((filename, frame_idx))
                except Exception as e: print(f"警告: 加载文件 {filename} 时出错: {e}，已跳过。")
        if not self.frame_map: raise RuntimeError(f"在 {video_dir} 和 {target_dir} 中没有找到任何有效的 .pkl 文件。")

        # 加载参考姿态，但只保留身体部分
        full_ref_parts = self._load_ref_frame_and_parse(ref_file)
        self.ref_body_np = full_ref_parts[0] # [0] 是身体部分

    def _parse_keypoints_body_only(self, keypoints):
        # 新的解析函数，只返回身体部分
        if keypoints.shape[-1] > 2:
            keypoints = keypoints[:, :2]
        bp = self.model_cfg['body_points']
        return keypoints[0:bp]

    def _load_frame_and_parse_body_only(self, file_path, frame_idx):
        # 新的加载函数，只返回身体部分
        with open(file_path, 'rb') as fp: data = pickle.load(fp)
        keypoints = data[frame_idx]['keypoints']
        return self._parse_keypoints_body_only(keypoints)
    
    def _load_ref_frame_and_parse(self, file_path):
        # 这个函数可以保留，因为 __init__ 还需要用它来解析一次
        with open(file_path, 'rb') as fp: data = pickle.load(fp)
        keypoints = data['keypoints']
        if keypoints.shape[-1] > 2: keypoints = keypoints[:, :2]
        bp, fp, hp = self.model_cfg['body_points'], self.model_cfg['face_points'], self.model_cfg['hand_points']
        return (keypoints[0:bp], keypoints[bp:bp+fp], keypoints[bp+fp:bp+fp+hp], keypoints[bp+fp+hp:bp+fp+hp*2])

    def __len__(self):
        return len(self.frame_map)
    
    def __getitem__(self, idx):
        filename, frame_idx = self.frame_map[idx]
        video_path = os.path.join(self.video_dir, filename)
        target_path = os.path.join(self.target_dir, filename)
        
        # 1. 加载身体姿态数据 (Numpy格式)
        ref_body_np = self.ref_body_np
        video_body_np = self._load_frame_and_parse_body_only(video_path, frame_idx)
        target_body_np = self._load_frame_and_parse_body_only(target_path, frame_idx)
        
        # 2. 转换为以脖子为中心的相对坐标
        ref_neck_coord = ref_body_np[NECK_ID]
        video_neck_coord = video_body_np[NECK_ID]
        ref_body_relative_np = ref_body_np - ref_neck_coord
        video_body_relative_np = video_body_np - video_neck_coord
        
        # 3. 转换为 Tensor
        ref_body_t = torch.from_numpy(ref_body_relative_np.astype(np.float32))
        video_body_t = torch.from_numpy(video_body_relative_np.astype(np.float32))
        
        # 4. 计算真实的缩放比例作为标签 (使用绝对坐标计算)
        target_scales = calculate_ground_truth_scales(video_body_np, target_body_np)
        
        return ref_body_t, video_body_t, target_scales

# --- 训练循环 (Training Loop) ---
def main():
    # ... (加载配置不变) ...
    config = toml.load("config/config.toml"); train_cfg = config['training']; data_cfg = config['data']; model_cfg = config['model']
    
    # 准备数据
    dataset = RealPoseDataset(video_dir=data_cfg['video_dir'], target_dir=data_cfg['target_dir'], ref_file=data_cfg['ref_file'], model_cfg=model_cfg)
    train_loader = DataLoader(dataset, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=train_cfg['num_workers'], drop_last=True)

    # 初始化模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}")
    model = BodyPoseGraftingNetwork(
        body_points=model_cfg['body_points'],
        dims=model_cfg['dims'],
        feature_dims=model_cfg['feature_dims']
    ).to(device)
    
    criterion = nn.MSELoss(); optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])

    # 开始训练
    print("Starting training (Body Pose Only Simplified Model)...")
    for epoch in range(train_cfg['epochs']):
        model.train(); total_loss = 0
        
        # 修改: 训练循环现在接收的是 ref_body, video_body, target_scales
        for ref_body, video_body, target_scales in train_loader:
            ref_body, video_body, target_scales = ref_body.to(device), video_body.to(device), target_scales.to(device)
            
            target_scales = torch.clamp(target_scales, min=0.0, max=2.0)
            
            optimizer.zero_grad()
            
            predicted_scales = model(ref_body, video_body)
            # (可选, 但推荐) 同样约束预测值
            predicted_scales = torch.clamp(predicted_scales, min=0.0, max=2.0)

            print(predicted_scales[:2, :])
            
            loss = criterion(predicted_scales, target_scales)
            loss.backward(); optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{train_cfg['epochs']}, Average Body Scaling Loss: {avg_loss:.8f}")

    # 保存模型
    os.makedirs(os.path.dirname(model_cfg['save_path']), exist_ok=True)
    torch.save(model.state_dict(), model_cfg['save_path'])
    print(f"Training complete. Simplified model saved to {model_cfg['save_path']}")

if __name__ == '__main__':
    main()