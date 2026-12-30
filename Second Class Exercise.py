import numpy as np

X = np.array([
    [3, 1, 4],
    [2, 5, 1]
])

w = np.array([0.8, 0.2, 0.5])

b = -2

z = np.dot(X, w) + b

probability = 1 / (1 + np.exp(-z))

prediction = probability >= 0.5

print("Probability:", probability)
print("Prediction:", prediction)
