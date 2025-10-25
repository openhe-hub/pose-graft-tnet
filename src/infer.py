import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import toml
import pickle
import argparse

# --- 模型定义 ---
# (TNet, PointNetEncoder, HierarchicalPoseGraftingNetwork 的定义保持不变)
# ... 此处省略模型定义代码，与之前完全相同 ...

class TNet(nn.Module):
    def __init__(self, k=2):
        super(TNet, self).__init__()
        self.k = k
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(k, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1)
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, k * k)
        self.bn1, self.bn2, self.bn3, self.bn4, self.bn5 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024), nn.BatchNorm1d(512), nn.BatchNorm1d(256)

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
    def __init__(self, num_points, dims=2, feature_dims=1024):
        super(PointNetEncoder, self).__init__()
        self.tnet = TNet(k=dims)
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(dims, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, feature_dims, 1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(feature_dims)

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
    def __init__(self, body_points, face_points, hand_points, dims, feature_dims):
        super(HierarchicalPoseGraftingNetwork, self).__init__()
        self.body_points, self.face_points, self.hand_points, self.dims = body_points, face_points, hand_points, dims
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)
        self.face_encoder = PointNetEncoder(face_points, dims, feature_dims)
        self.hand_encoder = PointNetEncoder(hand_points, dims, feature_dims)
        total_feature_dim = (feature_dims * 4) * 2
        self.decoder = nn.Sequential(
            nn.Linear(total_feature_dim, 4096), nn.ReLU(), nn.BatchNorm1d(4096),
            nn.Linear(4096, 2048), nn.ReLU(), nn.BatchNorm1d(2048),
            nn.Linear(2048, (body_points + face_points + hand_points * 2) * dims)
        )

    def encode_pose(self, body, face, l_hand, r_hand):
        return torch.cat([self.body_encoder(body), self.face_encoder(face), self.hand_encoder(l_hand), self.hand_encoder(r_hand)], dim=1)

    def forward(self, ref_parts, video_parts):
        ref_full_feat = self.encode_pose(*ref_parts)
        video_full_feat = self.encode_pose(*video_parts)
        combined_feat = torch.cat([ref_full_feat, video_full_feat], dim=1)
        output_flat = self.decoder(combined_feat)
        grafted_parts, current_idx = {}, 0
        for part, points in [('body', self.body_points), ('face', self.face_points), ('l_hand', self.hand_points), ('r_hand', self.hand_points)]:
            num_coords = points * self.dims
            grafted_parts[part] = output_flat[:, current_idx:current_idx + num_coords].view(-1, points, self.dims)
            current_idx += num_coords
        return grafted_parts
        
# --- 辅助函数 ---

def load_model(config, device):
    """加载模型并设置到评估模式"""
    model_cfg = config['model']
    model = HierarchicalPoseGraftingNetwork(
        body_points=model_cfg['body_points'],
        face_points=model_cfg['face_points'],
        hand_points=model_cfg['hand_points'],
        dims=model_cfg['dims'],
        feature_dims=model_cfg['feature_dims']
    ).to(device)
    
    model.load_state_dict(torch.load(model_cfg['save_path'], map_location=device))
    # 切换到 .train() 模式进行推理，以解决 BatchNorm 层在数据未中心化时可能出现的运行统计量不准问题。
    # 这会强制 BatchNorm 使用当前单个样本的统计数据，起到类似实例归一化的效果。
    model.eval()
    print(f"模型已从 {model_cfg['save_path']} 加载。")
    return model

def parse_keypoints(keypoints, model_cfg):
    """将一个扁平的关键点数组拆分为身体、脸、手部分"""
    if keypoints.shape[-1] > 2:
        keypoints = keypoints[:, :2]

    bp, fp, hp = model_cfg['body_points'], model_cfg['face_points'], model_cfg['hand_points']
    
    body = keypoints[0:bp]
    face = keypoints[bp : bp+fp]
    l_hand = keypoints[bp+fp : bp+fp+hp]
    r_hand = keypoints[bp+fp+hp : bp+fp+hp*2]
    
    return body.astype(np.float32), face.astype(np.float32), l_hand.astype(np.float32), r_hand.astype(np.float32)

def combine_keypoints(parts_dict, model_cfg):
    """将模型输出的 parts 字典合并为一个扁平的关键点数组"""
    body, face, l_hand, r_hand = parts_dict['body'], parts_dict['face'], parts_dict['l_hand'], parts_dict['r_hand']
    return np.vstack([body, face, l_hand, r_hand])

# --- 推理主函数 ---

def main(args):
    # --- 加载配置和模型 ---
    try:
        config = toml.load(args.config)
    except FileNotFoundError:
        print(f"错误: 配置文件 {args.config} 未找到。")
        return
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = load_model(config, device)
    model_cfg = config['model']

    # !!! 新增代码: 加载用于归一化和反归一化的统计数据 !!!
    try:
        with open("config/pose_stats.pkl", 'rb') as f:
            stats = pickle.load(f)
            mean = torch.from_numpy(stats['mean'].astype(np.float32)).to(device)
            std = torch.from_numpy(stats['std'].astype(np.float32)).to(device)
            print("成功加载姿态统计数据 (mean/std) 用于推理。")
    except FileNotFoundError:
        raise RuntimeError("错误: 未找到 config/pose_stats.pkl。请确保此文件存在。")

    # --- 加载输入数据 ---
    print(f"加载参考姿态: {args.ref_pose}")
    with open(args.ref_pose, 'rb') as f:
        ref_data = pickle.load(f)
    
    print(f"加载视频姿态序列: {args.video_pose}")
    with open(args.video_pose, 'rb') as f:
        video_sequence = pickle.load(f)

    # --- 预处理参考姿态 ---
    ref_kps = ref_data['keypoints']
    ref_parts_np = parse_keypoints(ref_kps, model_cfg)
    ref_parts_t = tuple(
        ((torch.from_numpy(p).to(device) - mean) / std).unsqueeze(0) 
        for p in ref_parts_np
    )

    # --- 逐帧处理视频序列 ---
    # ##################################################################
    # ##########                【修改后的逻辑】                ##########
    # ##################################################################
    grafted_sequence_for_output = [] # 只需一个列表来存储新的嫁接结果
    total_frames = len(video_sequence)
    print(f"开始处理 {total_frames} 帧视频...")
    
    with torch.no_grad():
        for i, frame_data in enumerate(video_sequence):
            # 1. 预处理当前视频帧以进行推理
            video_kps = frame_data['keypoints']
            video_parts_np = parse_keypoints(video_kps, model_cfg)
            video_parts_t = tuple(
                ((torch.from_numpy(p).to(device) - mean) / std).unsqueeze(0)
                for p in video_parts_np
            )
            
            # 2. 模型推理
            predicted_parts_dict = model(ref_parts_t, video_parts_t)
            
            # 3. 后处理输出
            predicted_parts_np = {}
            for k, v in predicted_parts_dict.items():
                v_cpu = v.squeeze(0).cpu()
                # !!! 关键修改: 对输出进行反归一化，恢复原始坐标尺度 !!!
                v_unnormalized = v_cpu * std.cpu() + mean.cpu()
                predicted_parts_np[k] = v_unnormalized.numpy()
            grafted_kps = combine_keypoints(predicted_parts_np, model_cfg)
            
            # 4. 创建嫁接后的帧数据字典，保留原始元数据
            grafted_frame_data = frame_data.copy()
            grafted_frame_data['keypoints'] = grafted_kps
            
            grafted_sequence_for_output.append(grafted_frame_data)
            
            print(f"\r处理中: 帧 {i+1}/{total_frames}", end="")
    
    print("\n处理完成。")

    # --- 构建并保存最终的字典 ---
    final_output_dict = {
        'original': video_sequence, # 原始视频序列直接放入
        'grafted': grafted_sequence_for_output # 新生成的嫁接序列放入
    }

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    with open(args.output, 'wb') as f:
        pickle.dump(final_output_dict, f)
        
    print(f"包含 'original' 和 'grafted' 序列的字典已保存到: {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="使用训练好的模型进行姿态嫁接推理")
    parser.add_argument('--config', type=str, required=True, help="模型和训练配置文件的路径 (例如: config/config.toml)")
    parser.add_argument('--ref-pose', type=str, required=True, help="包含参考姿态的 .pkl 文件路径")
    parser.add_argument('--video-pose', type=str, required=True, help="包含驱动视频姿态序列的 .pkl 文件路径")
    parser.add_argument('--output', type=str, required=True, help="输出的嫁接后姿态序列 .pkl 文件路径")
    
    args = parser.parse_args()
    main(args)