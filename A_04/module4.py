import math
import numpy as np
from multilayer_perceptron import MultilayerPerceptron


def main():
    np.set_printoptions(precision=6, suppress=True)
    network = MultilayerPerceptron()
    samples = np.array([[1.0, 0.5, -0.5], [0.0, 0.0, 0.0],
                        [-1.0, 2.0, 0.25], [0.2, 0.4, 0.6]])
    print("Architecture: 3 -> 5 -> 5 -> 2 -> 2")
    print("Hidden activations: sigmoid; output activation: ReLU")
    for sample in samples:
        print(f"Input: {sample}   Output: {network.forward(sample)}")

    output, steps = network.forward(samples[0], return_steps=True)
    print("\nForward propagation for the first sample:")
    for step in steps:
        print(f"Layer {step['layer']}: z = {step['z']}; a = {step['a']}")

    values = samples[0].tolist()
    for layer, (weights, biases) in enumerate(zip(network.weights, network.biases)):
        next_values = []
        for neuron in range(len(biases)):
            z = float(biases[neuron]) + sum(
                values[i] * float(weights[i, neuron]) for i in range(len(values)))
            next_values.append(1 / (1 + math.exp(-z)) if layer < 3 else max(0, z))
        values = next_values
    np.testing.assert_allclose(output, values, rtol=1e-12, atol=1e-12)
    batch_output = network.forward(samples)
    np.testing.assert_allclose(batch_output, np.vstack([network.forward(x) for x in samples]))
    assert [step['a'].shape for step in steps] == [(5,), (5,), (2,), (2,)]
    assert all(np.all((step['a'] >= 0) & (step['a'] <= 1)) for step in steps[:3])
    assert np.all(batch_output >= 0)
    np.testing.assert_array_equal(network.relu([-2, 0, 3]), [0, 0, 3])
    try:
        network.forward([1, 2])
    except ValueError:
        pass
    else:
        raise AssertionError("An input with two features should be rejected.")
    print("\nAll verification checks passed.")


if __name__ == "__main__":
    main()
