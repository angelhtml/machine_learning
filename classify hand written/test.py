
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np

# Load dataset
mnist = keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize data
x_test = x_test / 255.0

# Load the model
loaded_model  = tf.keras.models.load_model("handwrite_model")

# Make prediction
sample_image = x_test[5]
prediction = loaded_model.predict(sample_image.reshape(1, 28, 28, 1))
predicit_digit = np.argmax(prediction)
print(f"Predicted digit: {predicit_digit}")

plt.imshow(sample_image)
plt.show()