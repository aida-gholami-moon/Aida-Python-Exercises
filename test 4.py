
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

history = model.fit(
    X_train,
    y_train,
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

print("Model 1 (16, 8)")
print(f"Test accuracy: {test_accuracy:.2%}")




model2 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(20, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax"),
])

model2.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history2 = model2.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=16,
    verbose=0,
)

test_loss2, test_accuracy2 = model2.evaluate(
    X_test,
    y_test,
    verbose=0,
)

print("\nModel 2 (20, 8)")
print(f"Test accuracy: {test_accuracy2:.2%}")




model3 = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax"),
])

model3.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history3 = model3.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=16,
    verbose=0,
)

test_loss3, test_accuracy3 = model3.evaluate(
    X_test,
    y_test,
    verbose=0,
)

print("\nModel 3 (32, 16)")
print(f"Test accuracy: {test_accuracy3:.2%}")




print("\nPredictions for three test samples:")

for i in range(3):

    sample = X_test[i].reshape(1, 4)

    probabilities = model3.predict(
        sample,
        verbose=0
    )[0]

    predicted_class = int(np.argmax(probabilities))

    print("\nSample", i + 1)
    print("Predicted species:", iris.target_names[predicted_class])
    print("Actual species:", iris.target_names[y_test[i]])

    for name, probability in zip(iris.target_names, probabilities):
        print(f"{name}: {probability:.2%}")
