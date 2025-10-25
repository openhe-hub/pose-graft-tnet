# 文件名: train.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import toml
import pickle

# --- 新增: 关键关节点ID定义 (为了代码清晰) ---
NECK_ID = 1
R_SHOULDER_ID = 2
L_SHOULDER_ID = 5

# --- 新增: 辅助函数，用于计算作为“真值标签”的缩放比例 ---
def calculate_ground_truth_scales(video_body_kps, target_body_kps):
    """
    根据驱动视频的身体姿态和目标身体姿态，计算出正确的左右臂缩放比例。
    这个函数的逻辑是对 graft_pose_v2 的“逆向工程”，以生成训练标签。
    """
    # 确保输入是 numpy 数组以便计算
    video_body = video_body_kps.numpy() if isinstance(video_body_kps, torch.Tensor) else video_body_kps
    target_body = target_body_kps.numpy() if isinstance(target_body_kps, torch.Tensor) else target_body_kps

    # 计算目标姿态中，脖子到左右肩膀的骨骼长度
    dist_target_l_shoulder = np.linalg.norm(target_body[L_SHOULDER_ID] - target_body[NECK_ID])
    dist_target_r_shoulder = np.linalg.norm(target_body[R_SHOULDER_ID] - target_body[NECK_ID])
    
    # 计算驱动视频姿态中，脖子到左右肩膀的骨骼长度
    dist_video_l_shoulder = np.linalg.norm(video_body[L_SHOULDER_ID] - video_body[NECK_ID])
    dist_video_r_shoulder = np.linalg.norm(video_body[R_SHOULDER_ID] - video_body[NECK_ID])

    # 真实的缩放比例就是两种姿态下骨骼长度的比值
    # 加上一个很小的数 1e-6 是为了防止除以零的错误
    scale_left = dist_target_l_shoulder / (dist_video_l_shoulder + 1e-6)
    scale_right = dist_target_r_shoulder / (dist_video_r_shoulder + 1e-6)

    # 返回一个包含两个缩放比例的 Tensor
    return torch.tensor([scale_left, scale_right], dtype=torch.float32)


# --- 1. 模型定义 (Model Definition) ---
# TNet 和 PointNetEncoder 保持不变
class TNet(nn.Module):
    # ... (这部分代码完全不变) ...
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
    # ... (这部分代码完全不变) ...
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

# --- 修改: HierarchicalPoseGraftingNetwork 模型 ---
class HierarchicalPoseGraftingNetwork(nn.Module):
    """
    混合模型: 编码完整的姿态，但解码器只输出我们需要的中间参数 (即左右臂的缩放比例)。
    """
    def __init__(self, body_points=18, face_points=68, hand_points=21, dims=2, feature_dims=1024):
        super(HierarchicalPoseGraftingNetwork, self).__init__()
        
        # 编码器部分保持不变，它负责理解输入的姿态
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)
        self.face_encoder = PointNetEncoder(face_points, dims, feature_dims)
        self.hand_encoder = PointNetEncoder(hand_points, dims, feature_dims)

        # 融合与解码模块
        total_feature_dim = (feature_dims * 4) * 2
        
        # --- 关键修改: 重新设计解码器 ---
        self.decoder = nn.Sequential(
            nn.Linear(total_feature_dim, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            # 最终输出层: 只需要输出2个值 (scale_left, scale_right)
            nn.Linear(256, 2),
            # 加上一个ReLU激活函数，确保输出的缩放比例是正数，这符合物理直觉
            nn.ReLU()
        )

    def encode_pose(self, body, face, l_hand, r_hand):
        # 编码逻辑不变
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
        
        # --- 关键修改: 模型的最终输出是预测的缩放比例 ---
        predicted_scales = self.decoder(combined_feat) # 输出形状为 (batch_size, 2)
        
        return predicted_scales

# --- 2. 数据处理 (Data Handling) ---

# --- 修改: RealPoseDataset 数据集类 ---
class RealPoseDataset(Dataset):
    """
    加载姿态数据，并为混合模型准备训练数据。
    输出: (参考姿态, 驱动视频姿态, 真实的缩放比例)
    """
    def __init__(self, video_dir, target_dir, ref_file, model_cfg):
        self.video_dir = video_dir
        self.target_dir = target_dir
        self.model_cfg = model_cfg
        
        # 建立帧地图的逻辑不变
        self.frame_map = []
        video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('_kps.pkl')])
        
        print("正在扫描数据集并建立帧地图...")
        for filename in video_files:
            target_path = os.path.join(target_dir, filename)
            if os.path.exists(target_path):
                try:
                    with open(target_path, 'rb') as fp:
                        data = pickle.load(fp)
                        num_frames = len(data)
                        if num_frames > 0:
                            for frame_idx in range(num_frames):
                                self.frame_map.append((filename, frame_idx))
                except Exception as e:
                    print(f"警告: 加载文件 {filename} 时出错: {e}，已跳过。")

        if not self.frame_map:
            raise RuntimeError(f"在 {video_dir} 和 {target_dir} 中没有找到任何有效的 .pkl 文件。")

        # 加载参考姿态的逻辑不变
        self.ref_parts = self._load_ref_frame_and_parse(ref_file)
        
        # --- 注意: 对于这个混合模型，我们不再需要 mean/std 归一化 ---
        # 因为模型学习的是比例关系，使用绝对坐标是稳定且正确的。
        # 所以，我们删除了加载 pose_stats.pkl 的代码。

    def _parse_keypoints(self, keypoints):
        # 此函数不变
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
        # 此函数不变
        with open(file_path, 'rb') as fp:
            data = pickle.load(fp)
        keypoints = data[frame_idx]['keypoints']
        return self._parse_keypoints(keypoints)
    
    def _load_ref_frame_and_parse(self, file_path):
        # 此函数不变
        with open(file_path, 'rb') as fp:
            data = pickle.load(fp)
        keypoints = data['keypoints']
        return self._parse_keypoints(keypoints)

    def __len__(self):
        return len(self.frame_map)
    
    def __getitem__(self, idx):
        # --- 关键修改: __getitem__ 的输出 ---
        filename, frame_idx = self.frame_map[idx]
        
        video_path = os.path.join(self.video_dir, filename)
        target_path = os.path.join(self.target_dir, filename)
        
        # 1. 加载所有需要的姿态数据 (Numpy格式)
        ref_parts_np = self.ref_parts
        video_parts_np = self._load_frame_and_parse(video_path, frame_idx)
        target_parts_np = self._load_frame_and_parse(target_path, frame_idx)
        
        # 2. 将输入姿态转换为 Tensor
        # --- 关键修改: 将所有姿态都转换为以脖子为原点的相对坐标 ---
        # 1. 获取各个姿态的脖子坐标
        ref_neck_coord = ref_parts_np[0][NECK_ID]     # [0]代表身体部分, NECK_ID=1
        video_neck_coord = video_parts_np[0][NECK_ID]
        
        # 2. 将所有部分的关键点都减去对应姿态的脖子坐标
        ref_parts_relative_np = [p - ref_neck_coord for p in ref_parts_np]
        video_parts_relative_np = [p - video_neck_coord for p in video_parts_np]
        
        # 3. 将相对坐标转换为 Tensor
        ref_parts_t = tuple(torch.from_numpy(p.astype(np.float32)) for p in ref_parts_relative_np)
        video_parts_t = tuple(torch.from_numpy(p.astype(np.float32)) for p in video_parts_relative_np)
        
        # 3. 计算真实的缩放比例作为我们的“标签”或“目标”
        #    我们只需要身体部分的数据来做这个计算
        video_body_kps = video_parts_np[0] 
        target_body_kps = target_parts_np[0]
        target_scales = calculate_ground_truth_scales(video_body_kps, target_body_kps)
        
        # 4. 返回模型的输入和我们新计算出的标签
        return ref_parts_t, video_parts_t, target_scales

# --- 3. 训练循环 (Training Loop) ---

def main():
    # --- 加载配置 (不变) ---
    try:
        config = toml.load("config/config.toml")
    except FileNotFoundError:
        print("错误: 未找到 config/config.toml 文件。")
        return
    
    train_cfg = config['training']
    data_cfg = config['data']
    model_cfg = config['model']
    
    # --- 准备数据 (不变) ---
    print("正在加载数据集 (混合模型版本)...")
    dataset = RealPoseDataset(
        video_dir=data_cfg['video_dir'],
        target_dir=data_cfg['target_dir'],
        ref_file=data_cfg['ref_file'],
        model_cfg=model_cfg
    )
    print(f"数据集加载完成，共找到 {len(dataset)} 个样本。")
    
    train_loader = DataLoader(dataset, batch_size=train_cfg['batch_size'], shuffle=True, num_workers=train_cfg['num_workers'])

    # --- 初始化模型、损失函数和优化器 (不变) ---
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
    print("Starting training (Hybrid Model)...")
    for epoch in range(train_cfg['epochs']):
        model.train()
        total_loss = 0
        
        # --- 关键修改: 训练循环的逻辑 ---
        # dataloader 现在输出的是 ref_parts, video_parts, target_scales
        for ref_parts, video_parts, target_scales in train_loader:
            # 将数据移动到GPU
            ref_parts = tuple(p.to(device) for p in ref_parts)
            video_parts = tuple(p.to(device) for p in video_parts)
            target_scales = target_scales.to(device) # 这是我们的真值标签
            target_scales = torch.clamp(target_scales, min=0.0, max=2.0)
            
            optimizer.zero_grad()
            
            # 模型直接预测缩放比例
            predicted_scales = model(ref_parts, video_parts)
            predicted_scales = torch.clamp(predicted_scales, min=0.0, max=2.0)
            
            # 计算预测比例和真实比例之间的MSE损失
            loss = criterion(predicted_scales, target_scales)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        # 更新打印信息，让我们知道现在是在看"Scaling Loss"
        print(f"Epoch {epoch+1}/{train_cfg['epochs']}, Average Scaling Loss: {avg_loss:.8f}")

    # --- 保存模型 (不变) ---
    os.makedirs(os.path.dirname(model_cfg['save_path']), exist_ok=True)
    torch.save(model.state_dict(), model_cfg['save_path'])
    print(f"Training complete. Model saved to {model_cfg['save_path']}")

if __name__ == '__main__':
    main()