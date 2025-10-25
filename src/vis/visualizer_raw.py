import pickle
import cv2
import numpy as np
from render_conf import draw_pose

filename = "1vdks2zevy_kps.pkl"
with open(f'datasets/chatsign_200_conf_v2/{filename}', 'rb') as fp:
    retargeted_data = pickle.load(fp)
with open(f'datasets/chatsign_200_wo_retarget/{filename}', 'rb') as fp:
    raw_data = pickle.load(fp)
with open(f'datasets/pose/ref.pkl', 'rb') as fp:
    ref_data = pickle.load(fp)

retargeted_im = draw_pose(retargeted_data[13]['keypoints'][:, :2], retargeted_data[0]['subset'])
raw_im = draw_pose(raw_data[13]['keypoints'][:, :2], raw_data[0]['subset'])
ref_im = draw_pose(ref_data['keypoints'][:, :2], ref_data['subset'])

# # Transpose the image from (C, H, W) to (H, W, C)
retargeted_im_to_save = retargeted_im.transpose(1, 2, 0)
raw_im_to_save = raw_im.transpose(1, 2, 0)
ref_im_to_save = ref_im.transpose(1, 2, 0)

# # Convert the image from RGB to BGR
retargeted_im_to_save = cv2.cvtColor(retargeted_im_to_save, cv2.COLOR_RGB2BGR)
raw_im_to_save = cv2.cvtColor(raw_im_to_save, cv2.COLOR_RGB2BGR)
ref_im_to_save = cv2.cvtColor(ref_im_to_save, cv2.COLOR_RGB2BGR)

# # Save the images
cv2.imwrite("output/retargeted_image.png", retargeted_im_to_save)
cv2.imwrite("output/raw_image.png", raw_im_to_save)
cv2.imwrite("output/ref_image.png", ref_im_to_save)
