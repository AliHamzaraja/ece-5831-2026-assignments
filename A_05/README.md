# Forward Propagation Assignment

## Files
- `rock-paper-scissors.ipynb`: loads an exported Teachable Machine Keras model; accepts new image; performs forward propagation and reports label and confidence.
- `mnist.ipynb`: defines MNIST class; trains/saves or reloads a CNN; displays and tests 50 handwritten PNG images with Success/Fail outputs.

## Required inputs you must supply
1. `teachable_model/keras_model.h5` and `teachable_model/labels.txt` from your own Teachable Machine training.
2. New unseen images in `test_images/` and update the example path in notebook.
3. `handwritten_digits/0_1.png` ... `handwritten_digits/9_5.png` exactly 28×28 grayscale, drawn in your handwriting (50 files).

## Run
Open notebooks in Jupyter/Colab/VS Code and run cells in order; TensorFlow model export compatibility may depend on the versions used. In Colab, upload required model and image folders first. 