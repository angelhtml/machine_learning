# Predic House Prices (Linear Regression)

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# sample data
data = {
    "Size": [500, 600, 700 ,800, 900],
    "Price": [100000, 120000, 140000, 160000, 180000]
}

df = pd.DataFrame(data)


# Prepare data
x = df[["Size"]] # Features (input)
y = df[["Price"]] #Target (output)


# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=.2)

# Create model
model = LinearRegression()
model.fit(x_train,y_train) # Train the model

# Make a prediction
prediction = model.predict([[270]])

print(prediction)

plt.scatter(x, y, color="blue")
plt.plot(x, model.predict(x), color='red')
plt.xlabel("size (m)")
plt.ylabel("price ($)")
plt.show()