import pickle
import cv2
import numpy as np
import os

# 假设你的 draw_pose 函数在这个文件里
# 如果不在，请确保这个 import 是有效的
from render_conf import draw_pose

# --- 1. 配置区 (在这里修改你的设置) ---

# --- 输入文件路径 ---
RESULT_PKL_PATH = "output/result_res.pkl"
REF_PKL_PATH = 'datasets/pose/ref.pkl'
RETARGETED_PKL_PATH = 'datasets/chatsign_200_conf_v2/1vdks2zevy_kps.pkl'

# --- 处理范围 ---
# 设置你想要处理的帧的起始和结束索引
# 例如，处理从第 0 帧到第 199 帧
START_INDEX = 0
END_INDEX = 35

# --- 输出设置 ---
# [新] 是否保存单张的合并图片 (e.g., combined_result_0.png)
SAVE_INDIVIDUAL_FRAMES = True 
# [新] 是否创建最终的视频文件
CREATE_VIDEO = True

# 如果 SAVE_INDIVIDUAL_FRAMES 为 True，图片将保存在这里
FRAMES_OUTPUT_DIR = 'output/combined_frames/'
# 如果 CREATE_VIDEO 为 True，视频将保存在这里
VIDEO_OUTPUT_PATH = 'output/final_result_video1.mp4'
# 视频的帧率 (Frames Per Second)
VIDEO_FPS = 3

# --- 样式配置 (与之前相同) ---
TITLES = ['Ref', 'Raw(Video)', 'Retargeted', 'PoseTNet']
TITLE_HEIGHT = 60
BACKGROUND_COLOR = (255, 255, 255)  # (B, G, R)
TEXT_COLOR = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.2
FONT_THICKNESS = 2


# --- 2. 辅助函数 (无需修改) ---

def add_title_to_image(image, title):
    """给单张图片顶部添加一个带标题的白色区域。"""
    h, w, _ = image.shape
    titled_image = np.full((h + TITLE_HEIGHT, w, 3), BACKGROUND_COLOR, dtype=np.uint8)
    titled_image[TITLE_HEIGHT:, :] = image
    (text_width, text_height), _ = cv2.getTextSize(title, FONT, FONT_SCALE, FONT_THICKNESS)
    text_x = (w - text_width) // 2
    text_y = (TITLE_HEIGHT + text_height) // 2
    cv2.putText(titled_image, title, (text_x, text_y), FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
    return titled_image

def process_and_convert_image(image_array_chw):
    """将 draw_pose 输出的 (C, H, W) 图像转换为 OpenCV 可用的 (H, W, C) BGR 格式。"""
    image_hwc = image_array_chw.transpose(1, 2, 0)
    image_bgr = cv2.cvtColor(image_hwc, cv2.COLOR_RGB2BGR)
    return image_bgr

# --- 3. 主处理逻辑 ---

def main():
    """主函数，执行加载、循环处理、合并、保存帧和导出视频的完整流程。"""
    
    # --- a. 准备工作 ---
    if SAVE_INDIVIDUAL_FRAMES:
        os.makedirs(FRAMES_OUTPUT_DIR, exist_ok=True)
    if CREATE_VIDEO:
        # 确保视频输出目录存在
        video_dir = os.path.dirname(VIDEO_OUTPUT_PATH)
        if video_dir:
            os.makedirs(video_dir, exist_ok=True)

    # --- b. 加载数据 ---
    print("正在加载数据文件...")
    try:
        with open(RESULT_PKL_PATH, 'rb') as fp: data = pickle.load(fp)
        with open(REF_PKL_PATH, 'rb') as fp: ref_data = pickle.load(fp)
        with open(RETARGETED_PKL_PATH, 'rb') as fp: retargeted_data = pickle.load(fp)
    except FileNotFoundError as e:
        print(f"错误: 无法找到文件 {e.filename}。请检查配置区的文件路径。")
        return
    print("数据加载完成。")

    # --- c. 安全性检查 ---
    num_frames = min(len(data['grafted']), len(data['original']), len(retargeted_data))
    actual_end_index = min(END_INDEX, num_frames)
    if actual_end_index < END_INDEX:
        print(f"警告: 设置的 END_INDEX ({END_INDEX}) 超出范围。将自动调整为 {START_INDEX} 到 {actual_end_index - 1}。")

    # --- d. 初始化视频写入器 (VideoWriter) ---
    video_writer = None

    # --- e. 开始循环处理 ---
    for index in range(START_INDEX, actual_end_index):
        print(f"\r处理中: 帧 {index}/{actual_end_index - 1}", end="")
        
        try:
            # 1. 生成四张原始图像
            image_sources = [
                draw_pose(ref_data['keypoints'][:, :2], ref_data['subset']),
                draw_pose(data['original'][index]['keypoints'][:, :2], data['grafted'][index]['subset']),
                draw_pose(retargeted_data[index]['keypoints'][:, :2], retargeted_data[index]['subset']),
                draw_pose(data['grafted'][index]['keypoints'], ref_data['subset'])
            ]
            
            # 2. 转换为 OpenCV 格式
            image_list_cv = [process_and_convert_image(img) for img in image_sources]

            # 3. 添加标题
            titled_images = [add_title_to_image(img, title) for img, title in zip(image_list_cv, TITLES)]
            
            # 4. 统一尺寸并合并
            base_h, base_w, _ = titled_images[0].shape
            resized_images = [cv2.resize(img, (base_w, base_h)) for img in titled_images]
            row1 = np.hstack((resized_images[0], resized_images[1]))
            row2 = np.hstack((resized_images[2], resized_images[3]))
            combined_image = np.vstack((row1, row2))
            
            # 5. [新] 写入视频帧
            if CREATE_VIDEO:
                # 如果是第一帧，则根据第一帧的尺寸初始化 VideoWriter
                if video_writer is None:
                    h, w, _ = combined_image.shape
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # 使用 'mp4v' 编码器，适用于 .mp4
                    video_writer = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, VIDEO_FPS, (w, h))
                    print(f"\n视频写入器已初始化，尺寸: {w}x{h}, FPS: {VIDEO_FPS}")
                
                video_writer.write(combined_image)
            
            # 6. [新] 保存单张图片 (如果开启)
            if SAVE_INDIVIDUAL_FRAMES:
                output_path = os.path.join(FRAMES_OUTPUT_DIR, f'combined_result_{index:04d}.png') # 使用 4 位补零命名
                cv2.imwrite(output_path, combined_image)

        except Exception as e:
            print(f"\n处理帧 {index} 时发生错误: {e}。跳过此帧。")
            continue

    # --- f. [新] 释放视频写入器，完成视频文件写入 ---
    if video_writer is not None:
        video_writer.release()
        print(f"\n视频成功保存到: {VIDEO_OUTPUT_PATH}")
    
    print("所有处理完成！")

if __name__ == '__main__':
    main()