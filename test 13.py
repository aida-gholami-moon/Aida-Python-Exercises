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
    X, y, test_size=0.10, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=1/9,
    random_state=42, stratify=y_train_val
)

tf.keras.utils.set_random_seed(42)

model_8 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model_8.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model_8.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40, batch_size=8, verbose=0
)

loss_8, accuracy_8 = model_8.evaluate(X_test, y_test, verbose=0)



tf.keras.utils.set_random_seed(42)

model_16 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model_16.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model_16.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40, batch_size=16, verbose=0
)

loss_16, accuracy_16 = model_16.evaluate(X_test, y_test, verbose=0)



tf.keras.utils.set_random_seed(42)

model_32 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model_32.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model_32.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40, batch_size=32, verbose=0
)

loss_32, accuracy_32 = model_32.evaluate(X_test, y_test, verbose=0)



print("Batch size 8 accuracy:", f"{accuracy_8:.2%}")
print("Batch size 16 accuracy:", f"{accuracy_16:.2%}")
print("Batch size 32 accuracy:", f"{accuracy_32:.2%}")
