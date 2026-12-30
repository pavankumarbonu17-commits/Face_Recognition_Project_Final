
import cv2
import numpy as np

def create_lbph_model():

    model = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )

    return model


def train_lbph_model(images, labels):

    model = create_lbph_model()

    model.train(
        list(images),
        np.array(labels, dtype=np.int32)
    )

    return model


def predict_face(model, face_image):

    label, confidence = model.predict(face_image)

    return label, confidence


if __name__ == "__main__":

    model = create_lbph_model()

    print("LBPH Model Created Successfully!")
