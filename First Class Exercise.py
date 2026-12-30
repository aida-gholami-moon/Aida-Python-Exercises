import numpy as np

x = np.array([3, 2])
w = np.array([0.8, 0.2])

b = -2

z = np.dot(x, w) + b

probability = 1 / (1 + np.exp(-z))

prediction = probability >= 0.5

print("Probability:", probability)
print("Prediction:", prediction)
