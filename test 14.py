import numpy as np
import tensorflow as tf

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

tf.keras.utils.set_random_seed(42)


digits = load_digits()

X = digits.images
y = digits.target


mask = (y == 0) | (y == 1)

X = X[mask]
y = y[mask]

y = (y == 1).astype(np.float32)


number_of_examples = len(X)
X = X.reshape(number_of_examples, -1)


X = X.astype(np.float32) / 16.0


X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.10,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=1/9,
    random_state=42,
    stratify=y_train_val
)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=16,
    verbose=1
)


test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\nExercise 15 Results")

print("Test Accuracy:", f"{test_accuracy:.2%}")

print("Training Loss:", history.history["loss"][-1])

print("Test Loss:", test_loss)


weights, bias = model.layers[0].get_weights()

print("\nWeights:")
print(weights.flatten())

print("\nBias:")
print(bias[0])
