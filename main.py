"""Trains the network on 8x8 pictures of handwritten digits and shows its mistakes."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from network import Network

EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.1


def main():
    digits = load_digits()
    images = digits.data / 16.0  # pixel values from 0..16 to 0..1
    train_x, test_x, train_y, test_y = train_test_split(
        images, digits.target, test_size=0.25, random_state=0, stratify=digits.target)

    network = Network(inputs=64, hidden=32, outputs=10)
    random = np.random.default_rng(0)
    errors = []
    for epoch in range(EPOCHS):
        order = random.permutation(len(train_x))  # a new order every time
        batches = [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]
        errors.append(np.mean([
            network.train_step(train_x[batch], train_y[batch], LEARNING_RATE) for batch in batches]))
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: training error {errors[-1]:.3f}")

    predicted = network.predict(test_x)
    print(f"This network:        {np.mean(predicted == test_y):.1%} correct on {len(test_y)} new images")
    baseline = LogisticRegression(max_iter=2000).fit(train_x, train_y)
    print(f"Logistic regression: {baseline.score(test_x, test_y):.1%} correct (scikit-learn, to compare)")

    wrong = np.flatnonzero(predicted != test_y)[:6]
    figure = plt.figure(figsize=(10, 5))
    curve = figure.add_subplot(1, 2, 1)
    curve.plot(errors, color="#1f77b4")
    curve.set_title("Training error")
    curve.set_xlabel("epoch")
    for place, index in zip((3, 4, 5, 9, 10, 11), wrong):
        axis = figure.add_subplot(2, 6, place + 1)
        axis.imshow(test_x[index].reshape(8, 8), cmap="gray_r")
        axis.set_title(f"said {predicted[index]}, is {test_y[index]}", fontsize=8)
        axis.axis("off")
    figure.tight_layout(h_pad=2.0)
    figure.savefig("docs/result.png", dpi=110)
    print("Saved docs/result.png")


if __name__ == "__main__":
    main()
