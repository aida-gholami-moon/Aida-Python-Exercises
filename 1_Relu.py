
weight = 12
bias = -50


def relu(x):
    return max(0, x)


def prediction(metraj):
    return relu(weight * metraj + bias)


houses = [300, 600, 1000, 2000]


for x in houses:
    print("متراژ:", x, "قیمت:", prediction(x))
