
from sklearn.ensemble import RandomForestClassifier


def create_random_forest_model():

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    return model


if __name__ == "__main__":

    model = create_random_forest_model()

    print("Random Forest Model Created Successfully!")
    print(model)
