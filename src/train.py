import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from utils import load_dataset






DATA_PATH = r"D:\project\dataset\DiffSynFace"

print("Current Working Dir:", os.getcwd())
print("Dataset Exists:", os.path.exists(DATA_PATH))

print("Loading dataset...")
X, y = load_dataset(DATA_PATH, max_images=10000)

print("Dataset shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

base_model = MobileNetV2(
    input_shape=(128,128,3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(4, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Training model...")
history = model.fit(
    X_train, y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

os.makedirs("../models", exist_ok=True)
model.save("../models/age_classifier.h5")

# Save accuracy graph
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(['Train', 'Validation'])

os.makedirs("../results", exist_ok=True)
plt.savefig("../results/accuracy_plot.png")

print("Training complete!")