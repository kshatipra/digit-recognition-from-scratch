# Digit recognition from scratch

A neural network that reads handwritten digits, written with NumPy only. No PyTorch or TensorFlow, so every step is visible in the code.

![Training error and some digits it got wrong](docs/result.png)

It gets 97.6 % of 450 new images right. Logistic regression from scikit-learn gets 96.9 % on the same images, so on this small dataset the hidden layer helps only a little.

## Run it

```
pip install -r requirements.txt
python3 main.py
```

Training takes a few seconds. The images come with scikit-learn: 1797 digits, 8x8 pixels each.

## How it works

The network has 64 inputs (one per pixel), 32 hidden neurons and 10 outputs (one per digit).

- **Forward:** multiply by the weights, set negative values to zero (ReLU), multiply again, turn the result into probabilities (softmax).
- **Backward:** work out how much each weight added to the error, starting at the output. This is backpropagation, and it's about six lines in `network.py`.
- **Step:** move each weight a little in the direction that makes the error smaller.

It's easy to get backpropagation slightly wrong without noticing, because the network often still learns something. So one test changes every weight by a tiny amount, measures how the error changes, and compares that with the calculated value. Run it with `pytest`.
