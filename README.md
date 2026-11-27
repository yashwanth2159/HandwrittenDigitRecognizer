# HandwrittenDigitRecognizer
Project Overview
The Handwritten Digit Recognition System is a deep learning project that uses a Convolutional Neural Network (CNN) to recognize handwritten numerical digits from 0 to 9.
The project uses the MNIST dataset, which contains grayscale images of handwritten digits. The CNN model learns patterns, shapes, and features from the images to classify handwritten digits accurately.
The model is trained, evaluated and tested using TensorFlow and Keras, with the aim of demonstrating the effectiveness of deep learning in image classification.

Features:
Recognizes handwritten digits from 0 to 9.
Uses a Convolutional Neural Network (CNN).
Trained on the MNIST dataset.
Image normalization and preprocessing.
Model evaluation using test data.
Classification report with precision, recall and F1-score.
Confusion matrix visualization.
Sample prediction visualization.
Misclassified image analysis.
Saves the trained model for future use.

Technologies Used:
Python – Programming language.
TensorFlow – Deep learning framework.
Keras – CNN model development and training.
NumPy – Numerical processing.
Matplotlib – Visualization of training and evaluation results.
Scikit-learn – Model evaluation and performance metrics.

Dataset:
The project uses the MNIST Handwritten Digit Dataset.
Training images: 60,000
Testing images: 10,000
Image size: 28 × 28 pixels.
Image type: Grayscale.
Classes: Digits 0–9.

Results:
The CNN model achieved a test accuracy of 99.17% on the MNIST dataset. The results demonstrate the effectiveness of convolutional neural networks in extracting image features and classifying handwritten digits.
The confusion matrix and misclassified images were also analyzed to understand the model's prediction errors.
