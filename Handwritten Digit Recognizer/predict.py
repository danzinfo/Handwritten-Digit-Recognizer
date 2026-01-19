import tensorflow as tf
import numpy as np
import os

# Load the trained model
model = tf.keras.models.load_model("custom_mnist_model.h5")

# Path to a folder of test images
test_dir = "..\Dataset\Test"   # change to your test folder path

# Loop through all images in the folder
for img_name in os.listdir(test_dir):
    img_path = os.path.join(test_dir, img_name)

    # Skip non-image files
    if not img_name.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    # Load and preprocess the image
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(28,28), color_mode="grayscale")
    img_array = tf.keras.preprocessing.image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = np.argmax(model.predict(img_array))
    print(f"{img_name} → Predicted digit: {prediction}")


