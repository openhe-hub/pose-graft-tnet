# 文件名: combine_images.py

import cv2
import numpy as np

# --- 1. 配置你的图片和标题 ---

# 输入：四张图片的路径
IMAGE_PATHS = [
    'output/ref.png',
    'output/video.png',
    'output/retargeted.png',
    'output/after_infer.png'
]

# 输入：对应这四张图片的标题
TITLES = [
    'Ref',
    'Raw(Video)',
    'Retargeted',
    'PoseTNet'
]

# 输出：最终合并后图片的保存路径
OUTPUT_PATH = 'combined_result.png'


# --- 2. 样式配置 (可以根据喜好修改) ---

# 标题栏的高度（像素）
TITLE_HEIGHT = 60
# 标题栏的背景颜色 (B, G, R) - 这里是白色
BACKGROUND_COLOR = (255, 255, 255)
# 标题文字的颜色 (B, G, R) - 这里是黑色
TEXT_COLOR = (0, 0, 0)
# 字体设置
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1.2
FONT_THICKNESS = 2


def add_title_to_image(image, title):
    """
    给单张图片顶部添加一个带标题的白色区域。
    """
    # 获取原图尺寸
    h, w, _ = image.shape
    
    # 创建一个新的、比原图更高的画布，作为标题栏的背景
    # 新画布的高度 = 原图高度 + 标题栏高度
    titled_image = np.full((h + TITLE_HEIGHT, w, 3), BACKGROUND_COLOR, dtype=np.uint8)
    
    # 将原图粘贴到新画布的下半部分
    titled_image[TITLE_HEIGHT:, :] = image
    
    # 计算文字的位置，使其在标题栏中居中
    (text_width, text_height), _ = cv2.getTextSize(title, FONT, FONT_SCALE, FONT_THICKNESS)
    text_x = (w - text_width) // 2
    text_y = (TITLE_HEIGHT + text_height) // 2
    
    # 在新画布的标题栏位置写上文字
    cv2.putText(titled_image, title, (text_x, text_y), FONT, FONT_SCALE, TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)
    
    return titled_image

def main():
    """
    主函数，执行加载、添加标题、合并和保存的完整流程。
    """
    # 1. 加载所有图片
    images = []
    for path in IMAGE_PATHS:
        img = cv2.imread(path)
        if img is None:
            print(f"错误: 无法加载图片 '{path}'。请检查路径是否正确。")
            # 创建一个黑色的占位图，防止程序崩溃
            img = np.zeros((400, 400, 3), dtype=np.uint8) 
        images.append(img)

    # 2. 为每张图片添加标题
    titled_images = [add_title_to_image(img, title) for img, title in zip(images, TITLES)]
    
    # 3. 统一所有图片的尺寸，以创建整齐的网格
    #    我们以第一张图片（加完标题后）的尺寸为标准
    base_h, base_w, _ = titled_images[0].shape
    resized_images = [cv2.resize(img, (base_w, base_h)) for img in titled_images]
    
    # 4. 将四张图片合并成 2x2 网格
    #    - 先将前两张图片水平合并成第一行
    #    - 再将后两张图片水平合并成第二行
    #    - 最后将两行垂直合并
    row1 = np.hstack((resized_images[0], resized_images[1]))
    row2 = np.hstack((resized_images[2], resized_images[3]))
    
    combined_image = np.vstack((row1, row2))
    
    # 5. 保存最终的图片
    try:
        cv2.imwrite(OUTPUT_PATH, combined_image)
        print(f"图片合并成功！已保存至: {OUTPUT_PATH}")
    except Exception as e:
        print(f"保存图片时出错: {e}")

if __name__ == '__main__':
    main()