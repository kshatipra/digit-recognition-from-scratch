"""A small neural network with one hidden layer, written with NumPy only."""

import numpy as np


class Network:
    def __init__(self, inputs: int, hidden: int, outputs: int, seed: int = 0):
        random = np.random.default_rng(seed)
        # Small random weights. The scaling keeps the signals from exploding or vanishing.
        self.weights1 = random.normal(0, np.sqrt(2 / inputs), (inputs, hidden))
        self.bias1 = np.zeros(hidden)
        self.weights2 = random.normal(0, np.sqrt(2 / hidden), (hidden, outputs))
        self.bias2 = np.zeros(outputs)

    def forward(self, images: np.ndarray) -> np.ndarray:
        """Returns one probability per digit for every image."""
        self.images = images
        self.hidden = np.maximum(0, images @ self.weights1 + self.bias1)  # ReLU
        return softmax(self.hidden @ self.weights2 + self.bias2)

    def gradients(self, probabilities: np.ndarray, labels: np.ndarray) -> list[np.ndarray]:
        """Backpropagation: how much each weight adds to the error, from the back to the front."""
        count = len(labels)
        error2 = probabilities.copy()
        error2[np.arange(count), labels] -= 1  # softmax with cross-entropy gives this simple form
        error2 /= count
        error1 = (error2 @ self.weights2.T) * (self.hidden > 0)  # ReLU passes only active neurons
        return [self.images.T @ error1, error1.sum(axis=0),
                self.hidden.T @ error2, error2.sum(axis=0)]

    def train_step(self, images: np.ndarray, labels: np.ndarray, learning_rate: float) -> float:
        """One small improvement. Returns the error before the step."""
        probabilities = self.forward(images)
        parameters = [self.weights1, self.bias1, self.weights2, self.bias2]
        for parameter, gradient in zip(parameters, self.gradients(probabilities, labels)):
            parameter -= learning_rate * gradient  # gradient descent: go downhill
        return cross_entropy(probabilities, labels)

    def predict(self, images: np.ndarray) -> np.ndarray:
        return self.forward(images).argmax(axis=1)


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turns any scores into probabilities that add up to 1."""
    scores = scores - scores.max(axis=1, keepdims=True)  # avoids overflow in exp
    powers = np.exp(scores)
    return powers / powers.sum(axis=1, keepdims=True)


def cross_entropy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Is small when the right digit gets a high probability."""
    right = probabilities[np.arange(len(labels)), labels]
    return float(-np.log(right + 1e-12).mean())
