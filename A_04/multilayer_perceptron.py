""" NumPy implementation of forward propagation for a 3-5-5-2-2 MLP."""
import numpy as np


class MultilayerPerceptron:
    """Three sigmoid hidden layers followed by a two-neuron ReLU output.

    Rows of a weight matrix correspond to input neurons: columns correspond
    to output neurons. Each layer computes z = a @ W + b.
    This demonstration uses fixed parameters and does not train the network.
    """

    def __init__(self):
        self.weights = [
            np.array([[0.2, -0.4, 0.6, 0.1, -0.3],
                      [0.5, 0.3, -0.2, 0.7, 0.4],
                      [-0.1, 0.8, 0.2, -0.5, 0.6]]),
            np.array([[0.3, -0.2, 0.4, 0.1, 0.5],
                      [-0.5, 0.6, 0.2, -0.3, 0.1],
                      [0.7, 0.1, -0.4, 0.5, -0.2],
                      [0.2, 0.4, 0.3, -0.6, 0.8],
                      [-0.3, 0.5, 0.6, 0.2, -0.1]]),
            np.array([[0.4, -0.2], [-0.1, 0.5], [0.3, 0.6],
                      [0.7, -0.4], [-0.5, 0.2]]),
            np.array([[0.8, -0.7], [0.4, 0.2]]),
        ]
        self.biases = [
            np.array([0.1, -0.1, 0.2, 0.0, 0.05]),
            np.array([-0.05, 0.1, 0.0, 0.15, -0.1]),
            np.array([0.1, -0.05]),
            np.array([0.05, 0.1]),
        ]

    @staticmethod
    def sigmoid(z):
        """Stable evaluation of 1 / (1 + exp(-z))."""
        return np.exp(-np.logaddexp(0.0, -np.asarray(z, dtype=float)))

    @staticmethod
    def relu(z):
        """Replace negative values with zero."""
        return np.maximum(0.0, z)

    def forward(self, inputs, return_steps=False):
        """Accept one sample (3,) or a batch (N, 3).

        Return (2,) or (N, 2), respectively. With return_steps=True,
        also return each layer's weighted sums and activated values.
        """
        activation = np.asarray(inputs, dtype=float)
        if activation.ndim not in (1, 2) or activation.shape[-1] != 3:
            raise ValueError("Use three features per sample: shape (3,) or (N, 3).")
        if not np.all(np.isfinite(activation)):
            raise ValueError("Input values must be finite numbers.")
        steps = []
        for index in range(4):
            weighted_sum = activation @ self.weights[index] + self.biases[index]
            activation = (self.sigmoid(weighted_sum) if index < 3
                          else self.relu(weighted_sum))
            steps.append({"layer": index + 1, "z": weighted_sum.copy(),
                          "a": activation.copy()})
        if return_steps:
            return activation, steps
        return activation
