import numpy as np
import pickle
import os
import toml

def calculate_stats_for_multiple_dirs(data_dirs):
    """
    遍历所有指定的 .pkl 文件目录，计算所有关键点的统一全局均值和标准差
    """
    all_keypoints = []
    
    for data_dir in data_dirs:
        print(f"正在扫描目录: {data_dir}...")
        if not os.path.isdir(data_dir):
            print(f"警告: 目录 {data_dir} 不存在，已跳过。")
            continue
            
        pkl_files = sorted([f for f in os.listdir(data_dir) if f.endswith('_kps.pkl')])

        for filename in pkl_files:
            file_path = os.path.join(data_dir, filename)
            try:
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                    if isinstance(data, list): # 检查是否是帧序列
                        for frame_data in data:
                            kps = frame_data['keypoints'][:, :2] 
                            all_keypoints.append(kps)
                    elif isinstance(data, dict) and 'keypoints' in data: # 检查是否是单帧参考文件
                        kps = data['keypoints'][:, :2]
                        all_keypoints.append(kps)

            except Exception as e:
                print(f"警告: 读取文件 {filename} 时出错: {e}, 已跳过。")
            
    if not all_keypoints:
        print("错误: 未能从任何指定目录中加载关键点。")
        return

    # 将所有关键点堆叠成一个大的 numpy 数组
    all_keypoints_np = np.vstack(all_keypoints) # Shape: (total_points, 2)
    
    # 计算均值和标准差
    mean = np.mean(all_keypoints_np, axis=0)
    std = np.std(all_keypoints_np, axis=0)
    
    # 为了避免除以零，如果标准差非常小，给它一个最小值
    std[std < 1e-6] = 1e-6
    
    print("-" * 30)
    print(f"计算完成！")
    print(f"统一全局均值 (mean): {mean}")
    print(f"统一全局标准差 (std): {std}")
    
    # 保存统计数据
    stats_path = "config/pose_stats.pkl"
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, 'wb') as f:
        pickle.dump({'mean': mean, 'std': std}, f)
    print(f"统一的统计数据已保存到: {stats_path}")
    print("-" * 30)


if __name__ == '__main__':
    # 从你的 config.toml 文件中读取 video_dir 和 target_dir
    config = toml.load("config/config.toml")
    data_cfg = config['data']
    
    # 将所有需要参与训练的数据目录都放进这个列表
    dirs_to_process = [
        data_cfg['video_dir'],
        data_cfg['target_dir']
    ]
    
    calculate_stats_for_multiple_dirs(dirs_to_process)