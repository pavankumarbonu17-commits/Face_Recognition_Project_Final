
import os
import cv2
import numpy as np

IMAGE_SIZE = (100, 100)

def load_dataset(dataset_path="dataset"):

    images = []
    labels = []
    class_names = []

    for folder in sorted(os.listdir(dataset_path)):

        folder_path = os.path.join(dataset_path, folder)

        if not os.path.isdir(folder_path):
            continue

        label = len(class_names)
        class_names.append(folder)

        for filename in os.listdir(folder_path):

            image_path = os.path.join(folder_path, filename)

            image = cv2.imread(image_path)

            if image is None:
                continue

            image = cv2.resize(image, IMAGE_SIZE)

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            images.append(image)
            labels.append(label)

    return (
        np.array(images),
        np.array(labels),
        class_names
    )


def preprocess_images(images):

    images = images.astype("float32") / 255.0

    return images


def convert_to_grayscale(images):

    gray_images = []

    for image in images:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

        gray_images.append(gray)

    return np.array(gray_images)


if __name__ == "__main__":

    images, labels, names = load_dataset()

    print("Dataset Loaded Successfully!")
    print("Total Images:", len(images))
    print("Total Classes:", len(names))
    print("Class Names:", names)

    processed = preprocess_images(images)

    print("Image Shape:", processed.shape)
