import numpy as np
import pytest

from network import Network, cross_entropy, softmax


def test_softmax_gives_probabilities_even_for_huge_scores():
    result = softmax(np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, 0.0]]))
    assert result.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert result[1, 0] == pytest.approx(1.0)


def test_cross_entropy_is_zero_for_a_perfect_answer():
    assert cross_entropy(np.array([[0.0, 1.0]]), np.array([1])) == pytest.approx(0.0, abs=1e-6)


def test_backpropagation_matches_a_measured_gradient():
    """Moves one weight a tiny bit and checks that the error changes as predicted."""
    random = np.random.default_rng(0)
    images, labels = random.random((5, 4)), np.array([0, 1, 2, 1, 0])
    network = Network(4, 6, 3)
    calculated = network.gradients(network.forward(images), labels)
    parameters = [network.weights1, network.bias1, network.weights2, network.bias2]

    step = 1e-6
    for parameter, gradient in zip(parameters, calculated):
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + step
            higher = cross_entropy(network.forward(images), labels)
            parameter[index] = original - step
            lower = cross_entropy(network.forward(images), labels)
            parameter[index] = original
            assert gradient[index] == pytest.approx((higher - lower) / (2 * step), abs=1e-5)


def test_learns_xor():
    """XOR cannot be solved with one straight line, so the hidden layer has to work."""
    images = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([0, 1, 1, 0])
    network = Network(2, 16, 2)
    for _ in range(2000):
        network.train_step(images, labels, 0.5)
    assert network.predict(images).tolist() == labels.tolist()
