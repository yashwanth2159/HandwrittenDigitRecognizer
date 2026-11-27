
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# 1. Load MNIST test dataset
(_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

# 2. Preprocess test images
X_test = X_test.astype("float32") / 255.0
X_test = X_test[..., np.newaxis]

# 3. Load the already trained model
model = tf.keras.models.load_model("digit_model.keras")

print("Model loaded successfully!")

# 4. Evaluate the model
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=1)

print("\n========== MODEL EVALUATION ==========")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

# 5. Generate predictions
predictions = model.predict(X_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

# 6. Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, y_pred, digits=4))

# 7. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

disp.plot(cmap="Blues", values_format="d")
plt.title("MNIST Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 8. Visualize sample predictions
plt.figure(figsize=(12, 8))

for i in range(15):
    plt.subplot(3, 5, i + 1)

    plt.imshow(X_test[i].squeeze(), cmap="gray")

    actual = y_test[i]
    predicted = y_pred[i]

    plt.title(f"Actual: {actual} | Pred: {predicted}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("sample_predictions.png")
plt.show()

# 9. Visualize misclassified images
misclassified_indices = np.where(y_test != y_pred)[0]

print("\nTotal misclassified images:", len(misclassified_indices))

plt.figure(figsize=(12, 8))

for i in range(min(15, len(misclassified_indices))):
    index = misclassified_indices[i]

    plt.subplot(3, 5, i + 1)
    plt.imshow(X_test[index].squeeze(), cmap="gray")

    plt.title(
        f"Actual: {y_test[index]} | Pred: {y_pred[index]}"
    )
    plt.axis("off")

plt.tight_layout()
plt.savefig("misclassified_images.png")
plt.show()

print("\nEvaluation completed successfully!")
