# 文件名: infer.py (只使用Body Pose的精简版)

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import toml
import pickle
import argparse
import copy

NECK_ID = 1

# --- 模型定义 (TNet 和 PointNetEncoder 不变, 必须与 train.py 一致) ---
class TNet(nn.Module):
    # ... (代码不变) ...
    def __init__(self, k=2): super(TNet, self).__init__(); self.k = k; self.conv1, self.conv2, self.conv3 = nn.Conv1d(k, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, 1024, 1); self.fc1, self.fc2, self.fc3 = nn.Linear(1024, 512), nn.Linear(512, 256), nn.Linear(256, k * k); self.bn1, self.bn2, self.bn3, self.bn4, self.bn5 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(1024), nn.BatchNorm1d(512), nn.BatchNorm1d(256)
    def forward(self, x): x = x.transpose(2, 1); x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = F.relu(self.bn3(self.conv3(x))); x = torch.max(x, 2, keepdim=True)[0]; x = x.view(-1, 1024); x = F.relu(self.bn4(self.fc1(x))); x = F.relu(self.bn5(self.fc2(x))); x = self.fc3(x); identity = torch.eye(self.k, device=x.device).view(1, self.k * self.k).repeat(x.size(0), 1); x = x + identity; x = x.view(-1, self.k, self.k); return x

class PointNetEncoder(nn.Module):
    # ... (代码不变) ...
    def __init__(self, num_points, dims=2, feature_dims=1024): super(PointNetEncoder, self).__init__(); self.tnet = TNet(k=dims); self.conv1, self.conv2, self.conv3 = nn.Conv1d(dims, 64, 1), nn.Conv1d(64, 128, 1), nn.Conv1d(128, feature_dims, 1); self.bn1, self.bn2, self.bn3 = nn.BatchNorm1d(64), nn.BatchNorm1d(128), nn.BatchNorm1d(feature_dims)
    def forward(self, x): trans_matrix = self.tnet(x); x = torch.bmm(x, trans_matrix); x = x.transpose(2, 1); x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = self.bn3(self.conv3(x)); x = torch.max(x, 2, keepdim=True)[0]; x = x.view(x.size(0), -1); return x

# --- 修改: 简化的 BodyPoseGraftingNetwork 模型 ---
class BodyPoseGraftingNetwork(nn.Module):
    def __init__(self, body_points=18, dims=2, feature_dims=1024):
        super(BodyPoseGraftingNetwork, self).__init__()
        self.body_encoder = PointNetEncoder(body_points, dims, feature_dims)
        total_feature_dim = feature_dims * 2
        self.decoder = nn.Sequential(nn.Linear(total_feature_dim, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Linear(512, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Linear(128, 2))
    def forward(self, ref_body, video_body):
        ref_body_feat, video_body_feat = self.body_encoder(ref_body), self.body_encoder(video_body)
        combined_feat = torch.cat([ref_body_feat, video_body_feat], dim=1)
        return self.decoder(combined_feat)

# --- 辅助函数 ---
def load_model(config, device):
    model_cfg = config['model']
    model = BodyPoseGraftingNetwork(
        body_points=model_cfg['body_points'],
        dims=model_cfg['dims'],
        feature_dims=model_cfg['feature_dims']
    ).to(device)
    model.load_state_dict(torch.load(model_cfg['save_path'], map_location=device))
    model.eval()
    print(f"精简版模型已从 {model_cfg['save_path']} 加载。")
    return model

def parse_keypoints(keypoints, model_cfg):
    # 这个函数需要保留，因为重建时需要用到所有部位
    if keypoints.shape[-1] > 2: keypoints = keypoints[:, :2]
    bp, fp, hp = model_cfg['body_points'], model_cfg['face_points'], model_cfg['hand_points']
    return (keypoints[0:bp].astype(np.float32), keypoints[bp:bp+fp].astype(np.float32), keypoints[bp+fp:bp+fp+hp].astype(np.float32), keypoints[bp+fp+hp:bp+fp+hp*2].astype(np.float32))

def combine_keypoints(parts_dict):
    return np.vstack([parts_dict['body'], parts_dict['face'], parts_dict['l_hand'], parts_dict['r_hand']])

def reconstruct_pose_from_scales(ref_parts_np, video_parts_np, predicted_scales):
    # 重建函数不变，它依然需要处理所有部位
    avg = (predicted_scales[0] + predicted_scales[1]) / 2
    scale_left, scale_right = avg, avg
    NECK_ID, R_SHOULDER_ID, R_ELBOW_ID, R_WRIST_ID, L_SHOULDER_ID, L_ELBOW_ID, L_WRIST_ID = 1, 2, 3, 4, 5, 6, 7
    ref_body, ref_face, _, _ = ref_parts_np
    video_body, _, video_l_hand, video_r_hand = video_parts_np
    grafted_pose = {'body': ref_body.copy(), 'face': ref_face.copy(), 'l_hand': np.zeros_like(video_l_hand), 'r_hand': np.zeros_like(video_r_hand)}
    vec_video_l_shoulder_elbow = video_body[L_ELBOW_ID] - video_body[L_SHOULDER_ID]; grafted_pose['body'][L_ELBOW_ID] = ref_body[L_SHOULDER_ID] + vec_video_l_shoulder_elbow * scale_left
    vec_video_l_elbow_wrist = video_body[L_WRIST_ID] - video_body[L_ELBOW_ID]; grafted_pose['body'][L_WRIST_ID] = grafted_pose['body'][L_ELBOW_ID] + vec_video_l_elbow_wrist * scale_left
    vec_video_r_shoulder_elbow = video_body[R_ELBOW_ID] - video_body[R_SHOULDER_ID]; grafted_pose['body'][R_ELBOW_ID] = ref_body[R_SHOULDER_ID] + vec_video_r_shoulder_elbow * scale_right
    vec_video_r_elbow_wrist = video_body[R_WRIST_ID] - video_body[R_ELBOW_ID]; grafted_pose['body'][R_WRIST_ID] = grafted_pose['body'][R_ELBOW_ID] + vec_video_r_elbow_wrist * scale_right
    grafted_l_wrist_coord = grafted_pose['body'][L_WRIST_ID]; grafted_pose['l_hand'] = grafted_l_wrist_coord + (video_l_hand - video_body[L_WRIST_ID]) * scale_left
    grafted_r_wrist_coord = grafted_pose['body'][R_WRIST_ID]; grafted_pose['r_hand'] = grafted_r_wrist_coord + (video_r_hand - video_body[R_WRIST_ID]) * scale_right
    return grafted_pose

# --- 主函数 ---
def main(args):
    # ... (加载配置不变) ...
    config = toml.load(args.config); device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); print(f"Using device: {device}"); model = load_model(config, device); model_cfg = config['model']
    
    # 加载数据
    with open(args.ref_pose, 'rb') as f: ref_data = pickle.load(f)
    with open(args.video_pose, 'rb') as f: video_sequence = pickle.load(f)

    # 预处理参考姿态
    ref_parts_np = parse_keypoints(ref_data['keypoints'], model_cfg)
    ref_body_np = ref_parts_np[0]
    ref_neck_coord = ref_body_np[NECK_ID]
    ref_body_relative_np = ref_body_np - ref_neck_coord
    ref_body_t = torch.from_numpy(ref_body_relative_np.astype(np.float32)).unsqueeze(0).to(device)

    # 逐帧处理
    grafted_sequence_for_output = []
    total_frames = len(video_sequence); print(f"开始处理 {total_frames} 帧视频...")
    with torch.no_grad():
        for i, frame_data in enumerate(video_sequence):
            # 1. 准备视频帧的身体数据
            video_parts_np = parse_keypoints(frame_data['keypoints'], model_cfg)
            video_body_np = video_parts_np[0]
            video_neck_coord = video_body_np[NECK_ID]
            video_body_relative_np = video_body_np - video_neck_coord
            video_body_t = torch.from_numpy(video_body_relative_np.astype(np.float32)).unsqueeze(0).to(device)
            
            # 2. 模型推理
            predicted_scales_tensor = model(ref_body_t, video_body_t)
            predicted_scales_tensor = torch.clamp(predicted_scales_tensor, min=0.0, max=2.0)
            predicted_scales_np = predicted_scales_tensor.squeeze(0).cpu().numpy()

            print(predicted_scales_np)
            
            # 3. 后处理: 使用所有部位的绝对坐标进行重建
            predicted_parts_dict = reconstruct_pose_from_scales(ref_parts_np, video_parts_np, predicted_scales_np)
            
            # 4. 合并并保存
            grafted_kps = combine_keypoints(predicted_parts_dict)
            grafted_frame_data = frame_data.copy(); grafted_frame_data['keypoints'] = grafted_kps
            grafted_sequence_for_output.append(grafted_frame_data)
            print(f"\r处理中: 帧 {i+1}/{total_frames}", end="")
            
    print("\n处理完成。")
    final_output_dict = {'original': video_sequence, 'grafted': grafted_sequence_for_output}
    output_dir = os.path.dirname(args.output);
    if output_dir: os.makedirs(output_dir, exist_ok=True)
    with open(args.output, 'wb') as f: pickle.dump(final_output_dict, f)
    print(f"字典已保存到: {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="使用简化的 Body-Only 模型进行姿态嫁接推理")
    parser.add_argument('--config', type=str, required=True, help="配置文件路径"); parser.add_argument('--ref-pose', type=str, required=True, help="参考姿态 .pkl 文件路径"); parser.add_argument('--video-pose', type=str, required=True, help="驱动视频姿态序列 .pkl 文件路径"); parser.add_argument('--output', type=str, required=True, help="输出 .pkl 文件路径"); args = parser.parse_args(); main(args)