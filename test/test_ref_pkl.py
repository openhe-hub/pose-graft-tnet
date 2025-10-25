import pickle

with open('datasets/pose/ref.pkl', 'rb') as fp:
    data = pickle.load(fp)

print(data['keypoints'].shape)