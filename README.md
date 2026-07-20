# Sign Language MNIST Classification

This project is a Jupyter notebook workflow for training and evaluating dense and convolutional neural networks on the Sign Language MNIST dataset. It includes data inspection, preprocessing, model training, augmentation, evaluation, and error analysis.

## Dataset

[Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) from Kaggle — 28x28 grayscale images representing 24 static American Sign Language letters (A-Y, excluding J and Z, since those require motion).

- Training set: 27,455 samples
- Test set: 7,172 samples
- Each row is a label plus 784 pixel columns (flattened 28x28 image)


## What the Notebook Does

1. Loads the training and test CSVs and checks shapes and label ranges.
2. Visualizes class distribution and random sample images.
3. Normalizes pixel values and remaps labels to contiguous indices.
4. Splits the training data into train/validation sets (stratified).
5. Builds and trains a **dense baseline model** (256-128-64-24, He initialization, dropout).
6. Evaluates the dense model, then retrains it on an augmented (rotated/shifted/zoomed) dataset.
7. Builds and trains a **convolutional model** (3 Conv2D+MaxPooling blocks, dense head, dropout).
8. Retrains the CNN using live data augmentation via `ImageDataGenerator`.
9. Reports best epoch/validation metrics, final test accuracy, a classification report, and a confusion matrix.
10. Visually inspects sample predictions against ground truth.

## Results

| Model                          | Test Accuracy | Test Loss |
| ------------------------------ | -------------: | --------: |
| Dense baseline                 |         80.16% |    0.8363 |
| Dense baseline + augmentation  |         91.45% |    0.2546 |
| CNN                            |         93.03% |    0.3489 |
| CNN + augmentation (final)     |     **99.44%** |    0.0119 |

The final augmented CNN reached a weighted F1-score of ~0.99 across all 24 classes, with per-class precision and recall mostly at or above 0.95. Data augmentation gave a large accuracy boost for both architectures, and the CNN substantially outperformed the dense network at every stage.

## Model Evaluation

The models were evaluated using:

- Test loss and test accuracy
- Precision, recall, and F1-score per class (classification report)
- Confusion matrix across all 24 letter classes
- Visual inspection of sample predictions vs. actual labels

## Requirements

You will need a Python environment with the following packages:

- TensorFlow / Keras
- NumPy, pandas
- Matplotlib, seaborn
- scikit-learn

The notebook also assumes Jupyter support for running `.ipynb` files, and benefits from a GPU for faster training (the recorded run used an NVIDIA RTX 3070 Laptop GPU).

## How to Run

1. Download `sign_mnist_train.csv` and `sign_mnist_test.csv` from Kaggle and place them alongside the notebook.
2. Open `sign_language_mnist.ipynb` in Jupyter Notebook, JupyterLab, or VS Code.
3. Run the cells from top to bottom.
4. Review the printed metrics, learning curves, classification report, and confusion matrix.

## Notes

- Labels in the raw dataset skip index 9 (J) and 25 (Z), so labels are remapped to a contiguous 0-23 range before training.
- Pixel values are normalized to the range 0 to 1.
- Augmentation (rotation, zoom, width/height shift) is applied identically to both the dense and CNN pipelines for comparison.

## Possible Next Steps


- Try transfer learning with a pretrained image model.
- Extend to the excluded J/Z classes using video or motion data.
- Export the trained model for real-time webcam-based sign recognition.
