# neural network

import tensorflow as tf
from tensorflow import keras
import numpy as np

# Create simple dataset
# XOR gate: Learn this pattern
x = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]]) # XOR output


# Build a neural network
model = keras.Sequential([
    keras.layers.Dense(4, input_dim=2, activation="relu"), # hidden layer
    keras.layers.Dense(1, activation='sigmoid') # output layer
])

# Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train model
history = model.fit(x, y, epochs=2000, verbose=0)

# Test prediction
prediction = model.predict(x)


# Load the model
#loaded_model  = tf.keras.models.load_model("mymodel")
#prediction = loaded_model.predict(x)

for i in range(len(x)):
    if prediction[i][0] >= .5:
        print('Input:', x[i], "predicted: ", prediction[i][0], "actual: ", 1)
    else:
        print('Input:', x[i], "predicted: ", prediction[i][0], "actual: ", 0)

print("\n", model.summary())

# Save the model
model.save('mymodel')
