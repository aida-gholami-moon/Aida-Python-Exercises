import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

tf.keras.utils.set_random_seed(42)


digits = load_digits()

X = digits.images
y = digits.target

print("Images shape:", X.shape)
print("Labels shape:", y.shape)

mask = (y == 0) | (y == 1)
X = X[mask]
y = y[mask]

print("Filtered images:", X.shape)
print("Filtered labels:", y.shape)


y = (y == 1).astype(np.float32)

number_of_examples = len(X)
X = X.reshape(number_of_examples, -1)

print("Flattened shape:", X.shape)

X = X.astype(np.float32) / 16.0

print("Minimum:", X.min())
print("Maximum:", X.max())

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.10, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=1/9,
    random_state=42, stratify=y_train_val
)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("Number of features:", X_train.shape[1])
print("Number of training examples:", X_train.shape[0])

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.summary()

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40, batch_size=16, verbose=1
)

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_accuracy:.2%}")


for i in range(5):
    image = X_test[i]
    image_batch = image.reshape(1, 64)

    probability = model.predict(image_batch, verbose=0)[0, 0]
    predicted_label = int(probability >= 0.5)

    print("\nImage:", i + 1)
    print("Predicted probability of digit 1:", f"{probability:.2%}")
    print("Predicted digit:", predicted_label)
    print("Actual digit:", int(y_test[i]))

    plt.imshow(image.reshape(8, 8), cmap="gray")
    plt.title(f"Predicted: {predicted_label} | Actual: {int(y_test[i])}")
    plt.axis("off")
    plt.show()
