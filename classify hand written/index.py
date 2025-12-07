# image classifiction
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np


# Load dataset
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()
# x_train is image of the hand writes (use in inputs)
# y_train is the answer of the hand writes (use in outputs)


# Normalize data
x_train = x_train / 255.0
x_test = x_test / 255.0


# Build CNN model
model = keras.Sequential([
    keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    keras.layers.MaxPool2D((2,2)),
    keras.layers.Conv2D(64, (3,3), activation='relu'),
    keras.layers.MaxPool2D((2,2)),

    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))

# Test
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.2%}")

# save model
model.save("handwrite_model")

# Make prediction
sample_image = x_test[0]
prediction = model.predict(sample_image.reshape(1, 28, 28, 1))
predicit_digit = np.argmax(prediction)
print(f"Predicted digit: {predicit_digit}")

print(model.summary())

plt.imshow(sample_image)
plt.show()
