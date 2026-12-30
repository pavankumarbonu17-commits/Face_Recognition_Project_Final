from sklearn.neural_network import MLPClassifier

def create_ann_model():
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42
    )

    return model


if __name__ == "__main__":
    model = create_ann_model()

    print("ANN Model Created Successfully!")
    print(model)