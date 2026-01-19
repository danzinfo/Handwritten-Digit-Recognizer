#This script loads your custom dataset, trains the CNN model, and saves it.

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path to your dataset (folders 0–9 with images inside)
data_dir = "..\Dataset"   # change to your dataset path

# Preprocess images: grayscale, resize to 28x28, normalize
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(28,28),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical",
    subset="training"
)

val_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(28,28),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical",
    subset="validation"
)



# Build a simple CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer="adam",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# Train the model
model.fit(train_gen, validation_data=val_gen, epochs=25)

# Save the trained model
model.save("custom_mnist_model.h5")
print("Model saved as custom_mnist_model.h5")
