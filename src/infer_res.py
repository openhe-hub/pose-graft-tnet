# 文件名: infer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import toml
import pickle
import argparse
import copy

# --- 新增: 关键关节点ID定义 (为了代码清晰) ---
NECK_ID = 1
R_SHOULDER_ID = 2
L_SHOULDER_ID = 5

# --- 1. 模型定义 ---
# 这里的模型定义必须与新 train.py 中的模型定义完全一致
# TNet 和 PointNetEncoder 保持不变
class TNet(nn.Module):
    # ... (代码不变) ...
    def __init__(self, k=2):
        super(TNet, self).__init__()
        self.k = k
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(k, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1)
        self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, k * k)
        self.bn1, self.bn2, self.bn3, self.bn4, self.bn5 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024), nn.BatchNorm1d(512), nn.BatchNorm1d(256)

    def forward(self, x):
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]; x = x.view(-1, 1024)
        x = F.relu(self.bn4(self.fc1(x))); x = F.relu(self.bn5(self.fc2(x))); x = self.fc3(x)
        identity = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(x.size(0), 1)
        x = x + identity; x = x.view(-1, self.k, self.k)
        return x

class PointNetEncoder(nn.Module):
    # ... (代码不变) ...
    def __init__(self, num_points, dims=2, feature_dims=1024):
        super(PointNetEncoder, self).__init__()
        self.tnet = TNet(k=dims)
        self.conv1, self.conv2, self.conv3 = nn.Conv1d(dims, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, feature_dims, 1)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(feature_dims)

    def forward(self, x):
        trans_matrix = self.tnet(x); x = torch.bmm(x, trans_matrix); x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = self.bn3(self.conv3(x))
        x = torch.max(x, 2, keepdim=True)[0]; x = x.view(x.size(0), -1)
        return x

class HierarchicalPoseGraftingNetwork(nn.Module):
    # --- 这是新的混合模型架构 ---
    def __init__(self, body_points=18, face_points=68, hand_points=21, dims=2, feature_dims=1024):
        super(HierarchicalPoseGraftingNetwork, self).__init__()
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)
        self.face_encoder = PointNetEncoder(face_points, dims, feature_dims)
        self.hand_encoder = PointNetEncoder(hand_points, dims, feature_dims)
        total_feature_dim = (feature_dims * 4) * 2
        self.decoder = nn.Sequential(
            nn.Linear(total_feature_dim, 1024), nn.ReLU(), nn.BatchNorm1d(1024),
            nn.Linear(1024, 256), nn.ReLU(), nn.BatchNorm1d(256),
            nn.Linear(256, 2), # 输出2个值
            nn.ReLU()
        )

    def encode_pose(self, body, face, l_hand, r_hand):
        return torch.cat([self.body_encoder(body), self.face_encoder(face), self.hand_encoder(l_hand), self.hand_encoder(r_hand)], dim=1)

    def forward(self, ref_parts, video_parts):
        ref_full_feat = self.encode_pose(*ref_parts)
        video_full_feat = self.encode_pose(*video_parts)
        combined_feat = torch.cat([ref_full_feat, video_full_feat], dim=1)
        predicted_scales = self.decoder(combined_feat)
        return predicted_scales

# --- 2. 辅助函数 ---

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
    model.eval() # 切换到评估模式，这对于 BatchNorm 层很重要
    print(f"混合模型已从 {model_cfg['save_path']} 加载，并设置为 .eval() 模式。")
    return model

def parse_keypoints(keypoints, model_cfg):
    """将一个扁平的关键点数组拆分为身体、脸、手部分 (此函数不变)"""
    if keypoints.shape[-1] > 2:
        keypoints = keypoints[:, :2]

    bp, fp, hp = model_cfg['body_points'], model_cfg['face_points'], model_cfg['hand_points']
    
    body = keypoints[0:bp].astype(np.float32)
    face = keypoints[bp : bp+fp].astype(np.float32)
    l_hand = keypoints[bp+fp : bp+fp+hp].astype(np.float32)
    r_hand = keypoints[bp+fp+hp : bp+fp+hp*2].astype(np.float32)
    
    return body, face, l_hand, r_hand

def combine_keypoints(parts_dict):
    """将模型输出的 parts 字典合并为一个扁平的关键点数组 (此函数不变)"""
    body, face, l_hand, r_hand = parts_dict['body'], parts_dict['face'], parts_dict['l_hand'], parts_dict['r_hand']
    return np.vstack([body, face, l_hand, r_hand])

# --- 新增: 核心姿态重建函数 ---
def reconstruct_pose_from_scales(ref_parts_np, video_parts_np, predicted_scales):
    """
    使用DL模型预测出的缩放比例，通过确定的CV公式来重建最终的姿态。
    这是 graft_pose_v2 逻辑的实现。
    """
    scale_left, scale_right = predicted_scales[0], predicted_scales[1]
    
    # 定义关节点ID
    NECK_ID, R_SHOULDER_ID, R_ELBOW_ID, R_WRIST_ID = 1, 2, 3, 4
    L_SHOULDER_ID, L_ELBOW_ID, L_WRIST_ID = 5, 6, 7

    # 从元组中解包出各个身体部分
    ref_body, ref_face, _, _ = ref_parts_np
    video_body, _, video_l_hand, video_r_hand = video_parts_np

    # 1. 初始化嫁接后的姿态：大部分直接复制参考姿态
    grafted_pose = {
        'body': ref_body.copy(),
        'face': ref_face.copy(), # 脸部完全继承自参考图
        'l_hand': np.zeros_like(video_l_hand), # 先创建占位符
        'r_hand': np.zeros_like(video_r_hand)
    }

    # 2. 计算并应用手臂部分的 retargeting
    # 左臂
    vec_video_l_shoulder_elbow = video_body[L_ELBOW_ID] - video_body[L_SHOULDER_ID]
    grafted_pose['body'][L_ELBOW_ID] = ref_body[L_SHOULDER_ID] + vec_video_l_shoulder_elbow * scale_left
    
    vec_video_l_elbow_wrist = video_body[L_WRIST_ID] - video_body[L_ELBOW_ID]
    grafted_pose['body'][L_WRIST_ID] = grafted_pose['body'][L_ELBOW_ID] + vec_video_l_elbow_wrist * scale_left
    
    # 右臂
    vec_video_r_shoulder_elbow = video_body[R_ELBOW_ID] - video_body[R_SHOULDER_ID]
    grafted_pose['body'][R_ELBOW_ID] = ref_body[R_SHOULDER_ID] + vec_video_r_shoulder_elbow * scale_right

    vec_video_r_elbow_wrist = video_body[R_WRIST_ID] - video_body[R_ELBOW_ID]
    grafted_pose['body'][R_WRIST_ID] = grafted_pose['body'][R_ELBOW_ID] + vec_video_r_elbow_wrist * scale_right

    # 3. 计算并应用手部部分的 retargeting
    # 左手
    grafted_l_wrist_coord = grafted_pose['body'][L_WRIST_ID]
    grafted_pose['l_hand'] = grafted_l_wrist_coord + (video_l_hand - video_body[L_WRIST_ID]) * scale_left
    
    # 右手
    grafted_r_wrist_coord = grafted_pose['body'][R_WRIST_ID]
    grafted_pose['r_hand'] = grafted_r_wrist_coord + (video_r_hand - video_body[R_WRIST_ID]) * scale_right
    
    return grafted_pose

# --- 3. 推理主函数 ---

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

    # --- 加载输入数据 ---
    print(f"加载参考姿态: {args.ref_pose}")
    with open(args.ref_pose, 'rb') as f:
        ref_data = pickle.load(f)
    
    print(f"加载视频姿态序列: {args.video_pose}")
    with open(args.video_pose, 'rb') as f:
        video_sequence = pickle.load(f)

    # --- 预处理参考姿态 (只需一次) ---
    ref_kps = ref_data['keypoints']
    ref_parts_np = parse_keypoints(ref_kps, model_cfg)
    ref_parts_t = tuple(torch.from_numpy(p).unsqueeze(0).to(device) for p in ref_parts_np)

    # --- 关键修改: 将参考姿态转换为相对坐标 ---
    ref_neck_coord = ref_parts_np[0][NECK_ID]
    ref_parts_relative_np = [p - ref_neck_coord for p in ref_parts_np]
    ref_parts_t = tuple(torch.from_numpy(p).unsqueeze(0).to(device) for p in ref_parts_relative_np)

    # --- 逐帧处理视频序列 ---
    grafted_sequence_for_output = []
    total_frames = len(video_sequence)
    print(f"开始处理 {total_frames} 帧视频...")
    
    with torch.no_grad(): # 推理时禁用梯度计算
        for i, frame_data in enumerate(video_sequence):
            # 1. 预处理当前视频帧
            video_kps = frame_data['keypoints']
            video_parts_np = parse_keypoints(video_kps, model_cfg)

            # --- 关键修改: 将视频帧姿态转换为相对坐标 ---
            video_neck_coord = video_parts_np[0][NECK_ID]
            video_parts_relative_np = [p - video_neck_coord for p in video_parts_np]
            video_parts_t = tuple(torch.from_numpy(p).unsqueeze(0).to(device) for p in video_parts_relative_np)
            
            # 2. 模型推理: 预测缩放比例
            predicted_scales_tensor = model(ref_parts_t, video_parts_t)
            predicted_scales_tensor = torch.clamp(predicted_scales_tensor, min=0.0, max=2.0)
            predicted_scales_np = predicted_scales_tensor.squeeze(0).cpu().numpy() # (1, 2) -> (2,)

            print(predicted_scales_np)
            
            # 3. 后处理: 使用预测的比例和CV公式重建完整姿态
            predicted_parts_dict = reconstruct_pose_from_scales(ref_parts_np, video_parts_np, predicted_scales_np)
            
            # 4. 将重建的姿态部位合并成一个扁平数组
            grafted_kps = combine_keypoints(predicted_parts_dict)
            
            # 5. 创建嫁接后的帧数据字典，保留原始元数据
            grafted_frame_data = frame_data.copy()
            grafted_frame_data['keypoints'] = grafted_kps
            
            grafted_sequence_for_output.append(grafted_frame_data)
            
            # print(f"\r处理中: 帧 {i+1}/{total_frames}", end="")
    
    print("\n处理完成。")

    # --- 构建并保存最终的字典 (不变) ---
    final_output_dict = {
        'original': video_sequence,
        'grafted': grafted_sequence_for_output
    }

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    with open(args.output, 'wb') as f:
        pickle.dump(final_output_dict, f)
        
    print(f"包含 'original' 和 'grafted' 序列的字典已保存到: {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="使用混合模型进行姿态嫁接推理")
    parser.add_argument('--config', type=str, required=True, help="模型和训练配置文件的路径 (例如: config/config.toml)")
    parser.add_argument('--ref-pose', type=str, required=True, help="包含参考姿态的 .pkl 文件路径")
    parser.add_argument('--video-pose', type=str, required=True, help="包含驱动视频姿态序列的 .pkl 文件路径")
    parser.add_argument('--output', type=str, required=True, help="输出的嫁接后姿态序列 .pkl 文件路径")
    
    args = parser.parse_args()
    main(args)