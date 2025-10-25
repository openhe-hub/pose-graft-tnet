import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import toml
import pickle

# --- 1. 模型定义 (Model Definition) ---
# TNet 和 PointNetEncoder 保持不变
class TNet(nn.Module):
    """ 学习如何对输入的点集进行空间变换的 T-Net """
    def __init__(self, k=2):
        super(TNet, self).__init__()
        self.k = k
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        
        identity = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(x.size(0), 1)
        x = x + identity
        x = x.view(-1, self.k, self.k)
        return x

class PointNetEncoder(nn.Module):
    """ PointNet 编码器，用于提取姿态的全局特征 """
    def __init__(self, num_points, dims=2, feature_dims=1024):
        super(PointNetEncoder, self).__init__()
        self.tnet = TNet(k=dims)
        self.conv1 = nn.Conv1d(dims, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, feature_dims, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(feature_dims)

    def forward(self, x):
        trans_matrix = self.tnet(x)
        x = torch.bmm(x, trans_matrix)
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(x.size(0), -1)
        return x

class HierarchicalPoseGraftingNetwork(nn.Module):
    """ 最终的分层姿态嫁接网络 """
    def __init__(self, body_points=18, face_points=68, hand_points=21, dims=2, feature_dims=1024):
        super(HierarchicalPoseGraftingNetwork, self).__init__()
        self.body_points, self.face_points, self.hand_points, self.dims = body_points, face_points, hand_points, dims

        # 为每个部分创建独立的“专家”编码器
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)
        self.face_encoder = PointNetEncoder(face_points, dims, feature_dims)
        self.hand_encoder = PointNetEncoder(hand_points, dims, feature_dims) # 左右手共享

        # 融合与解码模块
        total_feature_dim = (feature_dims * 4) * 2 # (body+face+l_hand+r_hand) * 2
        self.decoder = nn.Sequential(
            nn.Linear(total_feature_dim, 4096), nn.ReLU(), nn.BatchNorm1d(4096),
            nn.Linear(4096, 2048), nn.ReLU(), nn.BatchNorm1d(2048),
            nn.Linear(2048, (body_points + face_points + hand_points * 2) * dims)
        )

    def encode_pose(self, body, face, l_hand, r_hand):
        body_feat = self.body_encoder(body)
        face_feat = self.face_encoder(face)
        l_hand_feat = self.hand_encoder(l_hand)
        r_hand_feat = self.hand_encoder(r_hand)
        return torch.cat([body_feat, face_feat, l_hand_feat, r_hand_feat], dim=1)

    def forward(self, ref_parts, video_parts):
        ref_body, ref_face, ref_l_hand, ref_r_hand = ref_parts
        video_body, video_face, video_l_hand, video_r_hand = video_parts
        
        ref_full_feat = self.encode_pose(ref_body, ref_face, ref_l_hand, ref_r_hand)
        video_full_feat = self.encode_pose(video_body, video_face, video_l_hand, video_r_hand)
        
        combined_feat = torch.cat([ref_full_feat, video_full_feat], dim=1)
        output_flat = self.decoder(combined_feat)
        
        grafted_parts = {}
        current_idx = 0
        grafted_parts['body'] = output_flat[:, current_idx : current_idx + self.body_points*self.dims].view(-1, self.body_points, self.dims)
        current_idx += self.body_points * self.dims
        grafted_parts['face'] = output_flat[:, current_idx : current_idx + self.face_points*self.dims].view(-1, self.face_points, self.dims)
        current_idx += self.face_points * self.dims
        grafted_parts['l_hand'] = output_flat[:, current_idx : current_idx + self.hand_points*self.dims].view(-1, self.hand_points, self.dims)
        current_idx += self.hand_points * self.dims
        grafted_parts['r_hand'] = output_flat[:, current_idx : current_idx + self.hand_points*self.dims].view(-1, self.hand_points, self.dims)
        
        return grafted_parts

# --- 2. 数据处理 (Data Handling) ---

class RealPoseDataset(Dataset):
    """
    加载真实的姿态数据 (.pkl 文件) 的数据集。
    正确处理每个 .pkl 文件中的多个帧。
    """
    def __init__(self, video_dir, target_dir, ref_file, model_cfg):
        self.video_dir = video_dir
        self.target_dir = target_dir
        self.model_cfg = model_cfg
        
        # --- 建立帧地图 ---
        self.frame_map = []
        video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('_kps.pkl')])
        
        print("正在扫描数据集并建立帧地图...")
        for filename in video_files:
            target_path = os.path.join(target_dir, filename)
            if os.path.exists(target_path):
                try:
                    with open(target_path, 'rb') as fp:
                        # 加载文件以获取帧数
                        data = pickle.load(fp)
                        num_frames = len(data)
                        if num_frames > 0:
                            # 为该文件的每一帧创建一个条目
                            for frame_idx in range(num_frames):
                                self.frame_map.append((filename, frame_idx))
                        else:
                            print(f"警告: 文件 {filename} 为空，已跳过。")
                except Exception as e:
                    print(f"警告: 加载文件 {filename} 时出错: {e}，已跳过。")

        if not self.frame_map:
            raise RuntimeError(f"在 {video_dir} 和 {target_dir} 中没有找到任何有效的、包含数据的 .pkl 文件。")

        # 加载并预处理共享的参考姿态 (假设参考姿态只有一个)
        self.ref_parts = self._load_ref_frame_and_parse(ref_file)
        
        # !!! 新增代码: 加载预计算的均值和标准差 !!!
        try:
            with open("config/pose_stats.pkl", 'rb') as f:
                stats = pickle.load(f)
                # 转换为 Tensor 以便后续计算
                self.mean = torch.from_numpy(stats['mean'].astype(np.float32))
                self.std = torch.from_numpy(stats['std'].astype(np.float32))
                print("成功加载姿态统计数据 (mean/std) 用于归一化。")
        except FileNotFoundError:
            raise RuntimeError("错误: 未找到 config/pose_stats.pkl 文件。请先运行脚本计算统一的统计数据。")

    def _parse_keypoints(self, keypoints):
        """根据模型配置，将关键点数组拆分为身体、脸、手"""
        if keypoints.shape[-1] > 2:
            keypoints = keypoints[:, :2]

        bp = self.model_cfg['body_points']
        fp = self.model_cfg['face_points']
        hp = self.model_cfg['hand_points']
        
        body = keypoints[0:bp]
        face = keypoints[bp : bp+fp]
        l_hand = keypoints[bp+fp : bp+fp+hp]
        r_hand = keypoints[bp+fp+hp : bp+fp+hp*2]
        
        return body, face, l_hand, r_hand

    def _load_frame_and_parse(self, file_path, frame_idx):
        """加载 pkl 文件中的特定帧并解析其关键点"""
        with open(file_path, 'rb') as fp:
            data = pickle.load(fp)
        keypoints = data[frame_idx]['keypoints']
        return self._parse_keypoints(keypoints)
    
    def _load_ref_frame_and_parse(self, file_path):
        """加载 pkl 文件中的特定帧并解析其关键点"""
        with open(file_path, 'rb') as fp:
            data = pickle.load(fp)
        keypoints = data['keypoints']
        return self._parse_keypoints(keypoints)

    def __len__(self):
        return len(self.frame_map)
    
    def __getitem__(self, idx):
        filename, frame_idx = self.frame_map[idx]
        
        video_path = os.path.join(self.video_dir, filename)
        target_path = os.path.join(self.target_dir, filename)
        
        video_parts_np = self._load_frame_and_parse(video_path, frame_idx)
        target_parts_np = self._load_frame_and_parse(target_path, frame_idx)
        
        # 1. 先将所有部分转换为 Tensor
        ref_parts_t_list = [torch.from_numpy(p.astype(np.float32)) for p in self.ref_parts]
        video_parts_t_list = [torch.from_numpy(p.astype(np.float32)) for p in video_parts_np]
        target_parts_t_list = [torch.from_numpy(p.astype(np.float32)) for p in target_parts_np]
        
        # !!! 关键修改: 对所有数据应用归一化 !!!
        ref_parts_t = tuple((p - self.mean) / self.std for p in ref_parts_t_list)
        video_parts_t = tuple((p - self.mean) / self.std for p in video_parts_t_list)
        target_parts_t = tuple((p - self.mean) / self.std for p in target_parts_t_list)
        
        return ref_parts_t, video_parts_t, target_parts_t

# --- 3. 训练循环 (Training Loop) ---

def main():
    # --- 从 config.toml 加载配置 ---
    try:
        config = toml.load("config/config.toml")
    except FileNotFoundError:
        print("错误: 未找到 config/config.toml 文件。请确保该文件存在于 config 目录中。")
        return
    
    # 将配置解包到独立的字典中以便使用
    train_cfg = config['training']
    data_cfg = config['data']
    model_cfg = config['model']
    
    # --- 准备数据 ---
    print("正在加载真实数据集...")
    dataset = RealPoseDataset(
        video_dir=data_cfg['video_dir'],
        target_dir=data_cfg['target_dir'],
        ref_file=data_cfg['ref_file'],
        model_cfg=model_cfg
    )
    print(f"数据集加载完成，共找到 {len(dataset)} 个样本。")
    
    train_loader = DataLoader(dataset, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=train_cfg['num_workers'])

    # --- 初始化模型、损失函数和优化器 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = HierarchicalPoseGraftingNetwork(
        body_points=model_cfg['body_points'],
        face_points=model_cfg['face_points'],
        hand_points=model_cfg['hand_points'],
        dims=model_cfg['dims'],
        feature_dims=model_cfg['feature_dims']
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=train_cfg['learning_rate'])

    # --- 开始训练 ---
    print("Starting training...")
    for epoch in range(train_cfg['epochs']):
        model.train()
        total_loss = 0
        for ref_parts, video_parts, target_parts in train_loader:
            ref_parts = tuple(p.to(device) for p in ref_parts)
            video_parts = tuple(p.to(device) for p in video_parts)
            
            optimizer.zero_grad()
            
            predicted_parts_dict = model(ref_parts, video_parts)
            
            pred_list = [predicted_parts_dict['body'], predicted_parts_dict['face'], 
                         predicted_parts_dict['l_hand'], predicted_parts_dict['r_hand']]
            pred_flat = torch.cat([p.view(p.size(0), -1) for p in pred_list], dim=1)
            
            target_flat = torch.cat([p.to(device).view(p.size(0), -1) for p in target_parts], dim=1)
            
            loss = criterion(pred_flat, target_flat)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{train_cfg['epochs']}, Average Loss: {avg_loss:.6f}")

    # --- 保存模型 ---
    os.makedirs(os.path.dirname(model_cfg['save_path']), exist_ok=True)
    torch.save(model.state_dict(), model_cfg['save_path'])
    print(f"Training complete. Model saved to {model_cfg['save_path']}")

if __name__ == '__main__':
    main()