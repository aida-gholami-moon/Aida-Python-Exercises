
import numpy as np
import tensorflow as tf

tf.keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)

number_of_houses = 1000

size = rng.uniform(600, 3000, number_of_houses)
bedrooms = rng.integers(1, 6, number_of_houses)
walkability = rng.uniform(0, 10, number_of_houses)
school_quality = rng.uniform(0, 10, number_of_houses)


X = np.column_stack([
    size,
    bedrooms,
    walkability,
    school_quality
]).astype(np.float32)


noise = rng.normal(0, 15, number_of_houses)

y = (
    50
    + 0.12 * size
    + 10 * bedrooms
    + 4 * walkability
    + 5 * school_quality
    + noise
).astype(np.float32)


indices = rng.permutation(number_of_houses)
split = int(number_of_houses * 0.8)

train_indices = indices[:split]
test_indices = indices[split:]

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]


normalizer = tf.keras.layers.Normalization()
normalizer.adapt(X_train)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),
    normalizer,

    tf.keras.layers.Dense(20, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),

    tf.keras.layers.Dense(1, activation="relu")
])


model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


history = model.fit(
    X_train,
    y_train,
    epochs=80,
    batch_size=32,
    validation_split=0.2,
    verbose=0
)

print("Training completed!")


test_loss, test_mae = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print(f"Test MAE: ${test_mae * 1000:,.0f}")


new_house = np.array(
    [[1800, 3, 7, 8]],
    dtype=np.float32
)

predicted_price = model.predict(
    new_house,
    verbose=0
)[0, 0]

print(f"Predicted price: ${predicted_price * 1000:,.0f}")
