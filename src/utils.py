import os
import cv2
import numpy as np

def load_dataset(data_path, img_size=(128,128), max_images=None):
    images = []
    labels = []

    age_map = {
        "20s": 0,
        "30s": 1,
        "40s": 2,
        "50s": 3
    }

    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".jpg") or file.endswith(".png"):

                parts = root.split(os.sep)

                if parts[-1] in age_map:
                    label = age_map[parts[-1]]

                    img_path = os.path.join(root, file)
                    img = cv2.imread(img_path)

                    if img is None:
                        continue

                    img = cv2.resize(img, (128,128))
                    images.append(img)
                    labels.append(label)

    X = np.array(images) / 255.0
    y = np.array(labels)

    return X, y