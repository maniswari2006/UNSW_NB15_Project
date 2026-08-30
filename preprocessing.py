import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder



# CREATE PROCESSED DATA FOLDER

os.makedirs("processed_data", exist_ok=True)



# FILE PATHS


features_path = "data/UNSW-NB15_features.csv"

data_files = [
    "data/UNSW-NB15_1.csv",
    "data/UNSW-NB15_2.csv",
    "data/UNSW-NB15_3.csv",
    "data/UNSW-NB15_4.csv"
]



# LOAD FEATURE NAMES


print("=" * 60)
print("LOADING FEATURE NAMES")
print("=" * 60)

features_df = pd.read_csv(
    features_path,
    encoding="latin1"
)

print("\nFeature file columns:")
print(features_df.columns.tolist())

feature_names = (
    features_df["Name"]
    .astype(str)
    .str.strip()
    .tolist()
)

print("\nNumber of feature names:", len(feature_names))

print("\nFirst 15 feature names:")
print(feature_names[:15])



# LOAD DATA FILES


print("\n" + "=" * 60)
print("LOADING UNSW-NB15 DATASET")
print("=" * 60)

dataframes = []

for file in data_files:

    print(f"\nLoading {file} ...")

    temp_df = pd.read_csv(
        file,
        header=None,
        names=feature_names,
        low_memory=False
    )

    print("Shape:", temp_df.shape)

    dataframes.append(temp_df)



# COMBINE DATASETS


print("\n" + "=" * 60)
print("COMBINING DATASETS")
print("=" * 60)

df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nCombined dataset shape:")
print(df.shape)



# SAMPLE DATA


SAMPLE_SIZE = 150000

if len(df) > SAMPLE_SIZE:

    print(f"\nSampling {SAMPLE_SIZE} rows...")

    df = df.sample(
        n=SAMPLE_SIZE,
        random_state=42
    )

print("Dataset shape after sampling:")
print(df.shape)



# DATA CLEANING


print("\n" + "=" * 60)
print("DATA CLEANING")
print("=" * 60)


# Remove duplicate rows

duplicates = df.duplicated().sum()

print("\nDuplicate rows:", duplicates)

df = df.drop_duplicates().copy()

print("Shape after removing duplicates:")
print(df.shape)



# CLEAN ATTACK CATEGORY


if "attack_cat" in df.columns:

    print("\nCleaning attack categories...")

    df["attack_cat"] = (
        df["attack_cat"]
        .astype("string")
        .str.strip()
        .str.replace(
            r"\s+",
            " ",
            regex=True
        )
    )



# MISSING VALUES


print("\nMissing values before cleaning:")

missing_values = df.isnull().sum()

print(
    missing_values[
        missing_values > 0
    ]
)


# Separate numerical and categorical columns

numerical_columns = df.select_dtypes(
    include=[np.number]
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object", "string"]
).columns.tolist()


# IMPORTANT:
# attack_cat is a target column.
# Missing values in it should be handled separately.

feature_categorical_columns = [
    col for col in categorical_columns
    if col != "attack_cat"
]


# Fill missing numerical values

for column in numerical_columns:

    if df[column].isnull().sum() > 0:

        df[column] = df[column].fillna(
            df[column].median()
        )


# Fill missing categorical feature values

for column in feature_categorical_columns:

    if df[column].isnull().sum() > 0:

        mode = df[column].mode()

        if len(mode) > 0:

            df[column] = df[column].fillna(
                mode.iloc[0]
            )

        else:

            df[column] = df[column].fillna(
                "Unknown"
            )


# Handle missing attack categories

if "attack_cat" in df.columns:

    df["attack_cat"] = (
        df["attack_cat"]
        .fillna("Normal")
        .astype(str)
        .str.strip()
    )


print("\nTotal missing values after cleaning:")
print(df.isnull().sum().sum())


# ============================================================
# DISPLAY IMPORTANT COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("CHECKING TARGET COLUMNS")
print("=" * 60)

print("\nAvailable important columns:")

for column in [
    "sbytes",
    "attack_cat",
    "label"
]:

    if column in df.columns:

        print(f"✓ {column} FOUND")

    else:

        print(f"✗ {column} NOT FOUND")



# FEATURE ENGINEERING


print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)


# Total bytes

if (
    "sbytes" in df.columns
    and "dbytes" in df.columns
):

    df["total_bytes"] = (
        df["sbytes"] +
        df["dbytes"]
    )


# Total packets

if (
    "spkts" in df.columns
    and "dpkts" in df.columns
):

    df["total_packets"] = (
        df["spkts"] +
        df["dpkts"]
    )


# Total load

if (
    "sload" in df.columns
    and "dload" in df.columns
):

    df["total_load"] = (
        df["sload"] +
        df["dload"]
    )


# Total loss

if (
    "sloss" in df.columns
    and "dloss" in df.columns
):

    df["total_loss"] = (
        df["sloss"] +
        df["dloss"]
    )


print("\nFeature engineering completed.")

print("Dataset shape after feature engineering:")
print(df.shape)



# DEFINE TARGET COLUMNS


target_columns = []

if "attack_cat" in df.columns:
    target_columns.append("attack_cat")

if "label" in df.columns:
    target_columns.append("label")



# CREATE FEATURE MATRIX


print("\n" + "=" * 60)
print("PREPARING FEATURE MATRIX")
print("=" * 60)


X = df.drop(
    columns=target_columns,
    errors="ignore"
).copy()



# REMOVE HIGH-CARDINALITY IP ADDRESS COLUMNS


print("\nRemoving raw IP address columns...")

ip_columns = [
    "srcip",
    "dstip"
]

for column in ip_columns:

    if column in X.columns:

        print(f"Removing {column}")

        X = X.drop(
            columns=column
        )


print("\nFeature matrix shape after removing IP columns:")
print(X.shape)



# IDENTIFY CATEGORICAL COLUMNS


categorical_columns = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()


print("\nCategorical columns to encode:")

print(categorical_columns)

print("\nNumber of categorical columns:")

print(len(categorical_columns))



# ENCODING

print("\n" + "=" * 60)
print("ENCODING")
print("=" * 60)

print("\nStarting encoding...")


encoders = {}


for i, column in enumerate(
    categorical_columns,
    start=1
):

    print(
        f"Encoding {i}/{len(categorical_columns)}: {column}"
    )

    encoder = LabelEncoder()

    X[column] = encoder.fit_transform(
        X[column]
        .astype(str)
        .str.strip()
    )

    encoders[column] = encoder


print("\nEncoding completed successfully.")


# ============================================================
# HANDLE INFINITE VALUES
# ============================================================

print("\nReplacing infinite values...")

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)


# Fill remaining missing values

X = X.fillna(
    X.median(numeric_only=True)
)


# Ensure everything is numerical

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)


X = X.fillna(
    X.median(numeric_only=True)
)


print(
    "Remaining missing values:",
    X.isnull().sum().sum()
)



# SCALING

print("\n" + "=" * 60)
print("SCALING")
print("=" * 60)

print("\nStarting StandardScaler...")


scaler = StandardScaler()


X_scaled = scaler.fit_transform(
    X
)


print("\nScaling completed successfully.")

print(
    "Final feature matrix shape:",
    X_scaled.shape
)



# BINARY CLASSIFICATION


print("\n" + "=" * 60)
print("BINARY CLASSIFICATION")
print("=" * 60)


if "attack_cat" in df.columns:

    # Normal = 0
    # Any attack = 1

    attack_categories = (
        df["attack_cat"]
        .astype(str)
        .str.strip()
        .str.lower()
    )


    y_binary = np.where(
        attack_categories == "normal",
        0,
        1
    )


    print("\nBinary class distribution:")

    unique, counts = np.unique(
        y_binary,
        return_counts=True
    )


    for cls, count in zip(
        unique,
        counts
    ):

        if cls == 0:

            print(
                f"Normal (0): {count}"
            )

        else:

            print(
                f"Attack (1): {count}"
            )


    (
        X_train_binary,
        X_test_binary,
        y_train_binary,
        y_test_binary

    ) = train_test_split(

        X_scaled,
        y_binary,

        test_size=0.2,

        random_state=42,

        stratify=y_binary
    )


    # Save using names expected by
    # ann_binary_classification.py

    np.save(
        "processed_data/X_bin_train.npy",
        X_train_binary
    )

    np.save(
        "processed_data/X_bin_test.npy",
        X_test_binary
    )

    np.save(
        "processed_data/y_bin_train.npy",
        y_train_binary
    )

    np.save(
        "processed_data/y_bin_test.npy",
        y_test_binary
    )


    print("\nBinary classification data saved.")

    print(
        "Training shape:",
        X_train_binary.shape
    )

    print(
        "Testing shape:",
        X_test_binary.shape
    )



# MULTICLASS CLASSIFICATION


print("\n" + "=" * 60)
print("MULTICLASS CLASSIFICATION")
print("=" * 60)


if "attack_cat" in df.columns:

    multiclass_encoder = LabelEncoder()


    cleaned_attack_categories = (
        df["attack_cat"]
        .astype(str)
        .str.strip()
        .str.replace(
            r"\s+",
            " ",
            regex=True
        )
    )


    y_multiclass = (
        multiclass_encoder.fit_transform(
            cleaned_attack_categories
        )
    )


    print("\nNumber of classes:")

    print(
        len(
            multiclass_encoder.classes_
        )
    )


    print("\nClasses:")

    print(
        multiclass_encoder.classes_
    )


    (
        X_train_multi,
        X_test_multi,
        y_train_multi,
        y_test_multi

    ) = train_test_split(

        X_scaled,
        y_multiclass,

        test_size=0.2,

        random_state=42,

        stratify=y_multiclass
    )


    np.save(
        "processed_data/X_multiclass_train.npy",
        X_train_multi
    )

    np.save(
        "processed_data/X_multiclass_test.npy",
        X_test_multi
    )

    np.save(
        "processed_data/y_multiclass_train.npy",
        y_train_multi
    )

    np.save(
        "processed_data/y_multiclass_test.npy",
        y_test_multi
    )

    np.save(
        "processed_data/multiclass_classes.npy",
        multiclass_encoder.classes_
    )


    print(
        "\nMulticlass classification data saved."
    )

    print(
        "Training shape:",
        X_train_multi.shape
    )

    print(
        "Testing shape:",
        X_test_multi.shape
    )


# ============================================================
# ANN REGRESSION
# ============================================================

print("\n" + "=" * 60)
print("REGRESSION")
print("=" * 60)


if "sbytes" in df.columns:

    y_regression = (
        df["sbytes"]
        .astype(float)
    )


    (
        X_train_reg,
        X_test_reg,
        y_train_reg,
        y_test_reg

    ) = train_test_split(

        X_scaled,
        y_regression,

        test_size=0.2,

        random_state=42
    )


    np.save(
        "processed_data/X_reg_train.npy",
        X_train_reg
    )

    np.save(
        "processed_data/X_reg_test.npy",
        X_test_reg
    )

    np.save(
        "processed_data/y_reg_train.npy",
        y_train_reg
    )

    np.save(
        "processed_data/y_reg_test.npy",
        y_test_reg
    )


    print("\nRegression data saved.")

    print(
        "Training shape:",
        X_train_reg.shape
    )

    print(
        "Testing shape:",
        X_test_reg.shape
    )



# SAVE COMPLETE FEATURE DATA


np.save(
    "processed_data/X_scaled.npy",
    X_scaled
)



# FINAL MESSAGE


print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 60)


print("\nFiles created in processed_data folder:")

for file in sorted(
    os.listdir("processed_data")
):

    print("✓", file)