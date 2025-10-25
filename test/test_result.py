# 文件名: analyze_results.py

import pickle
import numpy as np

# --- 配置 ---
# 设置你的结果文件路径
RESULT_FILE_PATH = 'output/result_res.pkl'
# ---

def analyze_pose_error(file_path):
    """
    加载推理结果文件，并计算 'grafted' 和 'original' 序列之间的 MPJPE。
    """
    # 1. 加载数据
    try:
        with open(file_path, 'rb') as fp:
            data = pickle.load(fp)
        print(f"成功加载文件: {file_path}")
    except FileNotFoundError:
        print(f"错误: 文件 '{file_path}' 未找到。请检查路径是否正确。")
        return
    except Exception as e:
        print(f"加载或处理文件时发生错误: {e}")
        return

    if 'original' not in data or 'grafted' not in data:
        print("错误: Pickle 文件中必须包含 'original' 和 'grafted' 两个键。")
        return

    original_sequence = data['original']
    grafted_sequence = data['grafted']

    if len(original_sequence) != len(grafted_sequence):
        print("警告: 'original' 和 'grafted' 序列的帧数不匹配！")
        num_frames = min(len(original_sequence), len(grafted_sequence))
    else:
        num_frames = len(original_sequence)
        
    if num_frames == 0:
        print("序列中没有帧可供比较。")
        return

    # 2. 逐帧计算误差
    per_frame_errors = []
    for i in range(num_frames):
        original_kps = original_sequence[i]['keypoints'][:, :2]
        grafted_kps = grafted_sequence[i]['keypoints']

        # 确保关键点形状一致
        if original_kps.shape != grafted_kps.shape:
            print(f"警告: 第 {i} 帧的形状不匹配，已跳过。")
            continue

        # 计算每个关节点的欧氏距离
        # (grafted_kps - original_kps) -> 计算 x, y 坐标的差值
        # **2 -> 平方
        # np.sum(..., axis=1) -> 将 x^2 和 y^2 相加
        # np.sqrt(...) -> 开方，得到每个点的距离
        distances = np.sqrt(np.sum((grafted_kps - original_kps)**2, axis=1))
        
        # 计算当前帧所有关节点的平均距离
        mean_error_for_frame = np.mean(distances)
        per_frame_errors.append(mean_error_for_frame)

    # 3. 打印结果
    if not per_frame_errors:
        print("未能计算任何帧的误差。")
        return
        
    # 计算所有帧的总体平均误差
    overall_average_error = np.mean(per_frame_errors)
    
    print("\n" + "="*30)
    print("      姿态嫁接误差分析结果")
    print("="*30)
    print(f"已处理的总帧数: {len(per_frame_errors)}")
    print(f"所有帧的平均关节误差 (Overall MPJPE): {overall_average_error:.4f} 像素")
    print("-"*30)
    
    print("\n每一帧的平均关节误差 (MPJPE per Frame):")
    for i, error in enumerate(per_frame_errors):
        # 使用 :04d 格式化帧编号，例如 0000, 0001, ...
        print(f"  - 帧 {i:04d}: {error:.4f} 像素")
        
if __name__ == '__main__':
    analyze_pose_error(RESULT_FILE_PATH)