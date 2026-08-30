# ============================================================
# ANN MULTICLASS CLASSIFICATION - UNSW-NB15
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# LOADING DATA
# ============================================================

print("=" * 60)
print("ANN MULTICLASS CLASSIFICATION")
print("=" * 60)

X_train = np.load(
    "processed_data/X_multiclass_train.npy"
)

X_test = np.load(
    "processed_data/X_multiclass_test.npy"
)

y_train = np.load(
    "processed_data/y_multiclass_train.npy"
)

y_test = np.load(
    "processed_data/y_multiclass_test.npy"
)

classes = np.load(
    "processed_data/multiclass_classes.npy",
    allow_pickle=True
)


print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\nNumber of classes:", len(classes))

print("\nClasses:")
print(classes)


# ============================================================
# NUMBER OF CLASSES
# ============================================================

num_classes = len(classes)


# ============================================================
# BUILD ANN MODEL
# ============================================================

model = Sequential([

    Input(shape=(X_train.shape[1],)),

    Dense(
        128,
        activation="relu"
    ),

    Dropout(0.3),

    Dense(
        64,
        activation="relu"
    ),

    Dropout(0.2),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        num_classes,
        activation="softmax"
    )

])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

print("\nModel Architecture:")

model.summary()


# ============================================================
# EARLY STOPPING
# ============================================================

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=5,

    restore_best_weights=True

)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\nTraining ANN Model...\n")

history = model.fit(

    X_train,

    y_train,

    validation_split=0.2,

    epochs=30,

    batch_size=256,

    callbacks=[early_stopping],

    verbose=1

)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_prob = model.predict(
    X_test,
    verbose=0
)

y_pred = np.argmax(
    y_prob,
    axis=1
)


# ============================================================
# EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)

recall = recall_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)

f1 = f1_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("ANN MULTICLASS CLASSIFICATION RESULTS")
print("=" * 60)

print("\nAccuracy :", accuracy)

print("Precision:", precision)

print("Recall   :", recall)

print("F1 Score :", f1)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred

)


print("\nConfusion Matrix:\n")

print(cm)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(

    classification_report(

        y_test,

        y_pred,

        target_names=classes,

        zero_division=0

    )

)


# ============================================================
# VISUALIZATION 1
# TRAINING VS VALIDATION ACCURACY
# ============================================================

print("\nGenerating Training vs Validation Accuracy...")

plt.figure(figsize=(10, 6))

plt.plot(

    history.history["accuracy"],

    label="Training Accuracy"

)

plt.plot(

    history.history["val_accuracy"],

    label="Validation Accuracy"

)

plt.title(
    "Training vs Validation Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(

    "training_validation_accuracy.png",

    dpi=100

)

plt.close()

print("✓ training_validation_accuracy.png saved")


# ============================================================
# VISUALIZATION 2
# TRAINING VS VALIDATION LOSS
# ============================================================

print("\nGenerating Training vs Validation Loss...")

plt.figure(figsize=(10, 6))

plt.plot(

    history.history["loss"],

    label="Training Loss"

)

plt.plot(

    history.history["val_loss"],

    label="Validation Loss"

)

plt.title(
    "Training vs Validation Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(

    "training_validation_loss.png",

    dpi=100

)

plt.close()

print("✓ training_validation_loss.png saved")


# ============================================================
# VISUALIZATION 3
# CONFUSION MATRIX HEATMAP
# ============================================================

print("\nGenerating Confusion Matrix...")

plt.figure(figsize=(14, 10))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    xticklabels=classes,

    yticklabels=classes

)

plt.title(
    "Confusion Matrix - ANN Multiclass Classification"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.tight_layout()

plt.savefig(

    "confusion_matrix_multiclass.png",

    dpi=100

)

plt.close()

print("✓ confusion_matrix_multiclass.png saved")


# ============================================================
# VISUALIZATION 4
# ACTUAL VS PREDICTED CLASSES
# ============================================================

print("\nGenerating Actual vs Predicted visualization...")

# Use only first 50 samples for fast visualization
num_samples = min(
    50,
    len(y_test)
)

actual_values = y_test[
    :num_samples
]

predicted_values = y_pred[
    :num_samples
]


plt.figure(
    figsize=(14, 6)
)


plt.scatter(

    range(num_samples),

    actual_values,

    label="Actual",

    marker="o",

    s=50

)


plt.scatter(

    range(num_samples),

    predicted_values,

    label="Predicted",

    marker="x",

    s=50

)


plt.title(
    "Actual vs Predicted Classes (First 50 Test Samples)"
)

plt.xlabel(
    "Sample Index"
)

plt.ylabel(
    "Class Index"
)

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(

    "actual_vs_predicted.png",

    dpi=100

)

plt.close()

print("✓ actual_vs_predicted.png saved")


# ============================================================
# VISUALIZATION 5
# ACTUAL VS PREDICTED WITH CLASS NAMES
# ============================================================

print("\nGenerating Actual vs Predicted Class Names visualization...")

# Only 30 samples for clear and fast visualization
num_samples_names = min(
    30,
    len(y_test)
)


plt.figure(
    figsize=(16, 8)
)


# ACTUAL VALUES

plt.scatter(

    range(num_samples_names),

    y_test[:num_samples_names],

    label="Actual",

    marker="o",

    s=70

)


# PREDICTED VALUES

plt.scatter(

    range(num_samples_names),

    y_pred[:num_samples_names],

    label="Predicted",

    marker="x",

    s=70

)


plt.title(
    "Actual vs Predicted Classes (First 30 Test Samples)"
)

plt.xlabel(
    "Sample Index"
)

plt.ylabel(
    "Attack Class"
)


plt.yticks(

    range(len(classes)),

    classes

)


plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(

    "actual_vs_predicted_class_names.png",

    dpi=100

)

plt.close()

print("✓ actual_vs_predicted_class_names.png saved")


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving ANN model...")

model.save(
    "ann_multiclass_model.keras"
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n" + "=" * 60)

print(
    "ANN MULTICLASS CLASSIFICATION COMPLETED SUCCESSFULLY"
)

print("=" * 60)


print("\nGenerated Files:")

print(
    "✓ training_validation_accuracy.png"
)

print(
    "✓ training_validation_loss.png"
)

print(
    "✓ confusion_matrix_multiclass.png"
)

print(
    "✓ actual_vs_predicted.png"
)

print(
    "✓ actual_vs_predicted_class_names.png"
)

print(
    "✓ ann_multiclass_model.keras"
)

# ============================================================
# VISUALIZATION 1
# TRAINING VS VALIDATION ACCURACY
# ============================================================

print("\nGenerating Training vs Validation Accuracy graph...")

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Training vs Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "training_validation_accuracy.png",
    dpi=150
)

plt.show(block=False)

plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 2
# TRAINING VS VALIDATION LOSS
# ============================================================

print("Generating Training vs Validation Loss graph...")

plt.figure(figsize=(10, 6))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Training vs Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "training_validation_loss.png",
    dpi=150
)

plt.show(block=False)

plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 3
# CONFUSION MATRIX
# ============================================================

print("Generating Confusion Matrix...")

plt.figure(figsize=(14, 10))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    xticklabels=classes,

    yticklabels=classes

)

plt.title(
    "Confusion Matrix - ANN Multiclass Classification"
)

plt.xlabel(
    "Predicted Class"
)

plt.ylabel(
    "Actual Class"
)

plt.xticks(
    rotation=45,
    ha="right"
)

plt.yticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix_multiclass.png",
    dpi=150
)

plt.show(block=False)

plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 4
# ACTUAL VS PREDICTED CLASSES
# ============================================================

print("Generating Actual vs Predicted visualization...")


# ------------------------------------------------------------
# Use only 50 samples for fast visualization
# ------------------------------------------------------------

num_samples = min(
    50,
    len(y_test)
)


actual_values = y_test[:num_samples]

predicted_values = y_pred[:num_samples]

sample_indices = np.arange(
    num_samples
)


plt.figure(figsize=(14, 6))


# Actual values

plt.scatter(

    sample_indices,

    actual_values,

    marker="o",

    label="Actual Class"

)


# Predicted values

plt.scatter(

    sample_indices,

    predicted_values,

    marker="x",

    label="Predicted Class"

)


plt.title(
    "Actual vs Predicted Classes (First 50 Test Samples)"
)

plt.xlabel(
    "Test Sample Index"
)

plt.ylabel(
    "Class"
)


plt.yticks(

    range(len(classes)),

    classes

)


plt.legend()

plt.grid(True)

plt.tight_layout()


plt.savefig(

    "actual_vs_predicted.png",

    dpi=150

)


plt.show(block=False)

plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 5
# ACTUAL VS PREDICTED ACCURACY COMPARISON
# ============================================================

print("Generating Correct vs Incorrect Predictions graph...")


# Check correct predictions

correct_predictions = (
    y_test == y_pred
)


correct_count = np.sum(
    correct_predictions
)


incorrect_count = np.sum(
    ~correct_predictions
)


plt.figure(
    figsize=(8, 6)
)


plt.bar(

    ["Correct Predictions", "Incorrect Predictions"],

    [

        correct_count,

        incorrect_count

    ]

)


plt.title(
    "Correct vs Incorrect Predictions"
)

plt.ylabel(
    "Number of Samples"
)

plt.grid(
    axis="y"
)


plt.tight_layout()


plt.savefig(

    "correct_vs_incorrect.png",

    dpi=150

)


plt.show(block=False)

plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION COMPLETED
# ============================================================

print("\n" + "=" * 60)

print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY")

print("=" * 60)


print("\nGenerated files:")

print("✓ training_validation_accuracy.png")

print("✓ training_validation_loss.png")

print("✓ confusion_matrix_multiclass.png")

print("✓ actual_vs_predicted.png")

print("✓ correct_vs_incorrect.png")