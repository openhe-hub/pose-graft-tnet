# 文件名: find_bad_frames.py

import os
import pickle
import numpy as np
import toml

# --- 配置 ---
CONFIG_PATH = "config/config.toml"
# 定义一个距离阈值，小于这个值的骨骼长度被认为是异常的
DISTANCE_THRESHOLD = 1.0  # 单位是像素，可以根据你的视频分辨率调整
# ---

# 关节点ID
NECK_ID = 1
R_SHOULDER_ID = 2
L_SHOULDER_ID = 5

def check_pose_file(file_path):
    """检查单个pkl文件中的每一帧"""
    try:
        with open(file_path, 'rb') as f:
            sequence = pickle.load(f)
    except Exception as e:
        print(f"无法读取文件 {file_path}: {e}")
        return

    bad_frames_found = False
    for i, frame_data in enumerate(sequence):
        try:
            keypoints = frame_data['keypoints']
            body = keypoints[0:18] # 只取身体部分

            # 计算脖子到肩膀的距离
            dist_left = np.linalg.norm(body[L_SHOULDER_ID] - body[NECK_ID])
            dist_right = np.linalg.norm(body[R_SHOULDER_ID] - body[NECK_ID])

            if dist_left < DISTANCE_THRESHOLD or dist_right < DISTANCE_THRESHOLD:
                if not bad_frames_found:
                    print(f"\n--- 在文件: {os.path.basename(file_path)} 中发现问题 ---")
                    bad_frames_found = True
                print(f"  - 帧 {i}: 左肩距={dist_left:.2f}, 右肩距={dist_right:.2f}  <-- 异常!")
        except (IndexError, KeyError):
            # 如果关键点数据不完整，也标记为问题
            if not bad_frames_found:
                print(f"\n--- 在文件: {os.path.basename(file_path)} 中发现问题 ---")
                bad_frames_found = True
            print(f"  - 帧 {i}: 关键点数据不完整或格式错误。")

def main():
    config = toml.load(CONFIG_PATH)
    video_dir = config['data']['video_dir']
    
    print(f"正在扫描目录 '{video_dir}' 中的异常姿态帧...")
    print(f"距离阈值设置为: {DISTANCE_THRESHOLD} 像素")
    
    for filename in sorted(os.listdir(video_dir)):
        if filename.endswith('_kps.pkl'):
            file_path = os.path.join(video_dir, filename)
            check_pose_file(file_path)

if __name__ == '__main__':
    main()