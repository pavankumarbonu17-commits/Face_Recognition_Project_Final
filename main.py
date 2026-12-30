
import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from preprocessing import (
    load_dataset,
    preprocess_images,
    convert_to_grayscale
)

from cnn_model import create_cnn_model
from ann_model import create_ann_model
from lbph_model import train_lbph_model
from evaluation import evaluate_model
from random_forest_model import create_random_forest_model


# Configuration
TEST_SIZE = 0.20
RANDOM_STATE = 42
EPOCHS = 25
BATCH_SIZE = 16


def plot_model_comparison(results):

    os.makedirs("results", exist_ok=True)

    names = list(results.keys())

    metrics = ["accuracy", "precision", "recall", "f1_score"]

    x = np.arange(len(names))
    width = 0.18

    plt.figure(figsize=(10, 6))

    for i, metric in enumerate(metrics):

        values = [
            results[name][metric] * 100
            for name in names
        ]

        plt.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=metric.capitalize()
        )

    plt.xticks(x, names)
    plt.ylabel("Score (%)")
    plt.ylim(0, 100)
    plt.title("CNN vs ANN vs LBPH vs Random Forest Performance")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/model_comparison.png")
    plt.show()


def main():

    print("\nFACE RECOGNITION PROJECT")
    print("========================")

    # 1. Load dataset
    images, labels, class_names = load_dataset("dataset")

    print("\nTotal images:", len(images))
    print("Total classes:", len(class_names))

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # 2. Train and test split
    X_train, X_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels
    )

    print("\nTraining images:", len(X_train))
    print("Testing images:", len(X_test))

    joblib.dump(class_names, "models/class_names.pkl")

    results = {}

    # 3. CNN MODEL
    print("\n========== CNN TRAINING ==========")

    X_train_cnn = preprocess_images(X_train)
    X_test_cnn = preprocess_images(X_test)

    cnn_model = create_cnn_model(
        input_shape=(100, 100, 3),
        num_classes=len(class_names)
    )

    early_stop = __import__(
        "tensorflow"
    ).keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = cnn_model.fit(
        X_train_cnn,
        y_train,
        validation_split=0.20,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=1
    )

    cnn_predictions = np.argmax(
        cnn_model.predict(X_test_cnn, verbose=0),
        axis=1
    )

    cnn_model.save("models/cnn_model.keras")

    results["CNN"] = evaluate_model(
        y_test, cnn_predictions, class_names, "CNN"
    )

    # CNN learning graph
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("CNN Training Accuracy")
    plt.legend()
    plt.savefig("results/cnn_training.png")
    plt.show()
    plt.close()

    # 4. ANN MODEL
    print("\n========== ANN TRAINING ==========")

    X_train_gray = convert_to_grayscale(X_train)
    X_test_gray = convert_to_grayscale(X_test)

    X_train_ann = (
        X_train_gray.reshape(len(X_train_gray), -1)
        .astype("float32") / 255.0
    )

    X_test_ann = (
        X_test_gray.reshape(len(X_test_gray), -1)
        .astype("float32") / 255.0
    )

    ann_model = create_ann_model()

    ann_model.fit(X_train_ann, y_train)

    ann_predictions = ann_model.predict(X_test_ann)

    joblib.dump(ann_model, "models/ann_model.pkl")

    results["ANN"] = evaluate_model(
        y_test, ann_predictions, class_names, "ANN"
    )

        # 5. RANDOM FOREST MODEL
    print("\n========== RANDOM FOREST TRAINING ==========")

    random_forest_model = create_random_forest_model()

    random_forest_model.fit(X_train_ann, y_train)

    rf_predictions = random_forest_model.predict(X_test_ann)

    joblib.dump(
        random_forest_model,
        "models/random_forest_model.pkl"
    )

    results["Random Forest"] = evaluate_model(
        y_test,
        rf_predictions,
        class_names,
        "Random Forest"
    )

    print("Random Forest Model Trained Successfully!")

    # 6. LBPH MODEL
    print("\n========== LBPH TRAINING ==========")

    lbph_model = train_lbph_model(
        X_train_gray,
        y_train
    )

    lbph_predictions = []

    for face in X_test_gray:

        predicted_label, confidence = lbph_model.predict(face)

        lbph_predictions.append(predicted_label)

    lbph_predictions = np.array(lbph_predictions)

    lbph_model.write("models/lbph_model.yml")

    results["LBPH"] = evaluate_model(
        y_test, lbph_predictions, class_names, "LBPH"
    )

    # 6. Model comparison
    print("\n========== FINAL RESULTS ==========")

    for name, scores in results.items():

        print("\n", name)

        for metric, value in scores.items():

            print(
                metric.capitalize(),
                ":",
                f"{value * 100:.2f}%"
            )

    best_model = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    print("\nBest model:", best_model)

    plot_model_comparison(results)

    # Save final results
    joblib.dump(results, "results/model_results.pkl")

    print("\nAll models trained successfully!")
    print("Models saved in models folder.")
    print("Graphs saved in results folder.")


if __name__ == "__main__":
    main()
