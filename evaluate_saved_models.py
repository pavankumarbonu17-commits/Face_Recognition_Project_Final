
import os
import cv2
import joblib
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from preprocessing import (
    load_dataset,
    preprocess_images,
    convert_to_grayscale
)
from evaluation import evaluate_model


def main():

    print("\nSAVED MODELS EVALUATION")
    print("=======================")

    # Load original dataset
    images, labels, class_names = load_dataset("dataset")

    # Recreate the same train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    results = {}

    # 1. CNN Evaluation
    print("\n========== CNN EVALUATION ==========")

    cnn_model = tf.keras.models.load_model(
        "models/cnn_model.keras"
    )

    X_test_cnn = preprocess_images(X_test)

    cnn_predictions = np.argmax(
        cnn_model.predict(X_test_cnn, verbose=0),
        axis=1
    )

    results["CNN"] = evaluate_model(
        y_test, cnn_predictions, class_names, "CNN"
    )

    # 2. ANN Evaluation
    print("\n========== ANN EVALUATION ==========")

    ann_model = joblib.load("models/ann_model.pkl")

    X_test_gray = convert_to_grayscale(X_test)

    X_test_ann = (
        X_test_gray.reshape(len(X_test_gray), -1)
        .astype("float32") / 255.0
    )

    ann_predictions = ann_model.predict(X_test_ann)

    results["ANN"] = evaluate_model(
        y_test, ann_predictions, class_names, "ANN"
    )

    # 3. LBPH Evaluation
    print("\n========== LBPH EVALUATION ==========")

    lbph_model = cv2.face.LBPHFaceRecognizer_create()
    lbph_model.read("models/lbph_model.yml")

    lbph_predictions = []

    for face in X_test_gray:
        predicted_label, confidence = lbph_model.predict(face)
        lbph_predictions.append(predicted_label)

    lbph_predictions = np.array(lbph_predictions)

    results["LBPH"] = evaluate_model(
        y_test, lbph_predictions, class_names, "LBPH"
    )

    # 4. Final Comparison
    print("\n========== FINAL MODEL COMPARISON ==========")

    for name, scores in results.items():

        print(f"\n{name}")

        for metric, value in scores.items():
            print(f"{metric}: {value * 100:.2f}%")

    best_model = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    print("\nBest Model:", best_model)

    # Save final results
    joblib.dump(
        results,
        "results/model_results.pkl"
    )

    print("\nAll evaluation results saved successfully!")
    print("File: results/model_results.pkl")


if __name__ == "__main__":
    main()
