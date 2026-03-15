import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("../models/age_classifier.h5")

age_labels = ["20s", "30s", "40s", "50s"]

img = cv2.imread("test.jpg")

if img is None:
    print("Error: test.jpg not found")
    exit()

img_resized = cv2.resize(img, (128,128))
img_resized = img_resized / 255.0
img_resized = np.reshape(img_resized, (1,128,128,3))

pred = model.predict(img_resized)
label = age_labels[np.argmax(pred)]

cv2.putText(img, f"Age: {label}", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

cv2.imshow("Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()