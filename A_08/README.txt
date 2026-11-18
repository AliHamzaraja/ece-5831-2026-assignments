KERAS NEURAL NETWORK AND CNN - ASSIGNMENT README
================================================

Student: Ali Hamza

SUBMISSION NOTEBOOKS
--------------------

1. Two_layer_net.ipynb
   Part 1: TwoLayerNetKeras class for MNIST digit classification.

2. CNN_cat_dog.ipynb
   Part 2: Keras convolutional neural network for cat/dog classification.



PART 1 - MNIST
--------------

Dataset: MNIST (Keras dataset), 60,000 training images and 10,000 test images.

Implementation: TwoLayerNetKeras using Keras dense layers.

Test accuracy: 95.80% (verified from the executed notebook).

The notebook includes training/testing, learning curves, evaluation, and prediction examples.



PART 2 - CAT AND DOG CNN
------------------------

Dataset: Cat and Dog image dataset from Canvas.

Usable images: 24,989 (12,500 cats; 12,489 dogs).

Split (stratified):
- Training: 17,492 images
- Validation: 3,748 images
- Testing: 3,749 images

Images are resized to 128 x 128 pixels.

Training: 10 epochs, batch size 32.

Final-epoch training accuracy: 79.61%.

Final-epoch validation accuracy: 78.74%.

Held-out test accuracy: 79.01%.

Test loss: 0.4564.

The executed notebook includes training/validation plots, test evaluation, a classification report, a confusion matrix, and 12 prediction examples.

The saved model was reloaded and verified successfully.



HOW TO RUN
----------

1. Install a working Python/Jupyter environment with Keras, TensorFlow, NumPy, Matplotlib, scikit-learn and Pillow.


2. Open each .ipynb file in Jupyter Notebook or VS Code and select a Python kernel with the required packages installed.

3. MNIST: Run all cells. Keras loads MNIST from its dataset library (or uses its local cache if already downloaded).

4. CNN: Place the Canvas Cat and Dog dataset ZIP beside the notebook, or edit DATA_SOURCE to point to its location before running all cells.


