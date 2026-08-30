import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# LOAD DATA
# ============================================================

X_train = np.load(
    "processed_data/X_reg_train.npy"
)

X_test = np.load(
    "processed_data/X_reg_test.npy"
)

y_train = np.load(
    "processed_data/y_reg_train.npy"
)

y_test = np.load(
    "processed_data/y_reg_test.npy"
)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

# ============================================================
# BUILD ANN REGRESSION MODEL
# ============================================================

model = Sequential()

model.add(
    Dense(
        128,
        activation="relu",
        input_shape=(X_train.shape[1],)
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)

model.add(
    Dropout(0.2)
)

model.add(
    Dense(
        32,
        activation="relu"
    )
)

model.add(
    Dense(
        1,
        activation="linear"
    )
)

# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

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
# PREDICTION
# ============================================================

y_pred = model.predict(
    X_test
).ravel()

# ============================================================
# EVALUATION METRICS
# ============================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

mse = mean_squared_error(
    y_test,
    y_pred
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    y_pred
)

print("\n" + "=" * 50)
print("ANN REGRESSION RESULTS")
print("=" * 50)

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)

# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    "ann_regression_model.keras"
)

print("\nANN Regression model saved successfully.")

# ============================================================
# VISUALIZATIONS - ANN REGRESSION
# ============================================================

print("\nGenerating Regression Visualizations...")

# ============================================================
# ALL REGRESSION VISUALIZATIONS IN ONE WINDOW
# ============================================================

print("\nGenerating Regression Visualizations...")

# Make predictions 1-dimensional
y_pred = model.predict(X_test).flatten()

# Number of samples for line graph
num_samples = min(100, len(y_test))

sample_indices = np.arange(num_samples)

actual_values = y_test[:num_samples]

predicted_values = y_pred[:num_samples]


# Number of samples for scatter and residual plots
scatter_samples = min(5000, len(y_test))

actual_scatter = y_test[:scatter_samples]

predicted_scatter = y_pred[:scatter_samples]

residuals = actual_scatter - predicted_scatter


# ============================================================
# CREATE ONE FIGURE WITH 4 GRAPHS
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 12)
)


# ============================================================
# GRAPH 1
# TRAINING VS VALIDATION LOSS
# ============================================================

axes[0, 0].plot(
    history.history["loss"],
    label="Training Loss"
)

axes[0, 0].plot(
    history.history["val_loss"],
    label="Validation Loss"
)

axes[0, 0].set_title(
    "Training vs Validation Loss"
)

axes[0, 0].set_xlabel(
    "Epoch"
)

axes[0, 0].set_ylabel(
    "Loss"
)

axes[0, 0].legend()

axes[0, 0].grid(True)


# ============================================================
# GRAPH 2
# ACTUAL VS PREDICTED
# ============================================================

axes[0, 1].plot(
    sample_indices,
    actual_values,
    marker="o",
    label="Actual Values"
)

axes[0, 1].plot(
    sample_indices,
    predicted_values,
    marker="x",
    label="Predicted Values"
)

axes[0, 1].set_title(
    "Actual vs Predicted Values"
)

axes[0, 1].set_xlabel(
    "Test Sample Index"
)

axes[0, 1].set_ylabel(
    "Target Value"
)

axes[0, 1].legend()

axes[0, 1].grid(True)


# ============================================================
# GRAPH 3
# ACTUAL VS PREDICTED SCATTER
# ============================================================

axes[1, 0].scatter(
    actual_scatter,
    predicted_scatter,
    alpha=0.5
)


min_value = min(
    actual_scatter.min(),
    predicted_scatter.min()
)

max_value = max(
    actual_scatter.max(),
    predicted_scatter.max()
)


axes[1, 0].plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction"
)

axes[1, 0].set_title(
    "Actual vs Predicted Scatter Plot"
)

axes[1, 0].set_xlabel(
    "Actual Values"
)

axes[1, 0].set_ylabel(
    "Predicted Values"
)

axes[1, 0].legend()

axes[1, 0].grid(True)


# ============================================================
# GRAPH 4
# RESIDUAL PLOT
# ============================================================

axes[1, 1].scatter(
    predicted_scatter,
    residuals,
    alpha=0.5
)

axes[1, 1].axhline(
    y=0,
    linestyle="--"
)

axes[1, 1].set_title(
    "Residual Plot"
)

axes[1, 1].set_xlabel(
    "Predicted Values"
)

axes[1, 1].set_ylabel(
    "Residuals"
)

axes[1, 1].grid(True)


# ============================================================
# FINAL DISPLAY
# ============================================================

plt.tight_layout()

plt.savefig(
    "ann_regression_all_visualizations.png",
    dpi=150
)

print("\nVisualization saved as:")
print("ann_regression_all_visualizations.png")

plt.show()