
import numpy as np
import tensorflow as tf

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

tf.keras.utils.set_random_seed(42)

iris = load_iris()

X = iris.data.astype(np.float32)
y = iris.target.astype(np.int32)

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.20,
    random_state=42,
    stratify=y_train_val,
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)
X_test = scaler.transform(X_test).astype(np.float32)

sizes = [0.20, 0.40, 0.60, 0.80, 1.00]

for size in sizes:

    X_small, _, y_small, _ = train_test_split(
        X_train,
        y_train,
        train_size=size,
        random_state=42,
        stratify=y_train,
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(4,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_small,
        y_small,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=16,
        verbose=0,
    )

    test_loss, test_accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0,
    )

    print(f"Data size: {size:.0%}")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print("----------------------")
