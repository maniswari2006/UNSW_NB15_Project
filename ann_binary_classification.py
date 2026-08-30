# ============================================================
# ANN BINARY CLASSIFICATION - UNSW-NB15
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
# LOAD PREPROCESSED DATA
# ============================================================

print("=" * 60)
print("ANN BINARY CLASSIFICATION")
print("=" * 60)


X_train = np.load(
    "processed_data/X_bin_train.npy"
)

X_test = np.load(
    "processed_data/X_bin_test.npy"
)

y_train = np.load(
    "processed_data/y_bin_train.npy"
)

y_test = np.load(
    "processed_data/y_bin_test.npy"
)


print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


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
        1,
        activation="sigmoid"
    )

])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]

)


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

y_probability = model.predict(
    X_test
)


y_pred = (

    y_probability > 0.5

).astype(int).flatten()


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
    zero_division=0
)


recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)


f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

conf_matrix = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("ANN BINARY CLASSIFICATION RESULTS")
print("=" * 60)


print("\nAccuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)


print("\nConfusion Matrix:")

print(conf_matrix)


print("\nClassification Report:")

print(

    classification_report(

        y_test,
        y_pred,

        target_names=[
            "Normal",
            "Attack"
        ],

        zero_division=0

    )

)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    "ann_binary_classification_model.keras"
)


print(
    "\nANN Binary Classification model saved successfully."
)


# ============================================================
# VISUALIZATION 1
# TRAINING VS VALIDATION ACCURACY
# ============================================================

print(
    "\nGenerating Training vs Validation Accuracy..."
)


plt.figure(
    figsize=(10, 6)
)


plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)


plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)


plt.title(
    "ANN Binary Classification - Training vs Validation Accuracy"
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
    "binary_training_validation_accuracy.png",
    dpi=150
)


plt.show(
    block=False
)


plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 2
# TRAINING VS VALIDATION LOSS
# ============================================================

print(
    "Generating Training vs Validation Loss..."
)


plt.figure(
    figsize=(10, 6)
)


plt.plot(
    history.history["loss"],
    label="Training Loss"
)


plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)


plt.title(
    "ANN Binary Classification - Training vs Validation Loss"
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
    "binary_training_validation_loss.png",
    dpi=150
)


plt.show(
    block=False
)


plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 3
# CONFUSION MATRIX
# ============================================================

print(
    "Generating Confusion Matrix..."
)


plt.figure(
    figsize=(8, 6)
)


sns.heatmap(

    conf_matrix,

    annot=True,

    fmt="d",

    xticklabels=[
        "Normal",
        "Attack"
    ],

    yticklabels=[
        "Normal",
        "Attack"
    ]

)


plt.title(
    "ANN Binary Classification - Confusion Matrix"
)


plt.xlabel(
    "Predicted Class"
)


plt.ylabel(
    "Actual Class"
)


plt.tight_layout()


plt.savefig(
    "binary_confusion_matrix.png",
    dpi=150
)


plt.show(
    block=False
)


plt.pause(1)

plt.close()


# ============================================================
# VISUALIZATION 4
# ACTUAL VS PREDICTED
# ============================================================

print(
    "Generating Actual vs Predicted..."
)


# Use only 50 samples for fast visualization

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


sample_indices = np.arange(
    num_samples
)


plt.figure(
    figsize=(14, 6)
)


# Actual values

plt.scatter(

    sample_indices,

    actual_values,

    marker="o",

    label="Actual"

)


# Predicted values

plt.scatter(

    sample_indices,

    predicted_values,

    marker="x",

    label="Predicted"

)


plt.title(
    "ANN Binary Classification - Actual vs Predicted"
)


plt.xlabel(
    "Test Sample Index"
)


plt.ylabel(
    "Class"
)


plt.yticks(

    [0, 1],

    [
        "Normal",
        "Attack"
    ]

)


plt.legend()

plt.grid(True)

plt.tight_layout()


plt.savefig(
    "binary_actual_vs_predicted.png",
    dpi=150
)


plt.show(
    block=False
)


plt.pause(1)

plt.close()


# ============================================================
# FINAL MESSAGE
# ============================================================

print(
    "\n" + "=" * 60
)


print(
    "BINARY CLASSIFICATION VISUALIZATIONS GENERATED SUCCESSFULLY!"
)


print(
    "=" * 60
)


print(
    "\nGenerated files:"
)


print(
    "1. binary_training_validation_accuracy.png"
)


print(
    "2. binary_training_validation_loss.png"
)


print(
    "3. binary_confusion_matrix.png"
)


print(
    "4. binary_actual_vs_predicted.png"
)