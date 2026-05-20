import cv2
import numpy as np

from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model

# ------------------------------------------------
# MASK MODEL
# ------------------------------------------------
base_model = VGG16(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False

inputs = Input(shape=(224,224,3))
x = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)
outputs = Dense(1, activation="sigmoid")(x)

model = Model(inputs, outputs)
model.load_weights("mask_weights.weights.h5")

# ------------------------------------------------
# FACE DETECTOR
# ------------------------------------------------
net = cv2.dnn.readNetFromCaffe(
    r"C:\Users\Mayank\Desktop\Theory\DL\Project\deploy.prototxt.txt",
    r"C:\Users\Mayank\Desktop\Theory\DL\Project\res10_300x300_ssd_iter_140000.caffemodel"
)

# ------------------------------------------------
# WEBCAM
# ------------------------------------------------
cap = cv2.VideoCapture(0)

print("Q = Quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    # Detect face every frame
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300,300)),
        1.0,
        (300,300),
        (104.0,177.0,123.0)
    )

    net.setInput(blob)
    detections = net.forward()

    found = False

    for i in range(detections.shape[2]):

        confidence = detections[0,0,i,2]

        if confidence > 0.5:

            box = detections[0,0,i,3:7] * np.array([w,h,w,h])
            (x1,y1,x2,y2) = box.astype("int")

            x1 = max(0,x1)
            y1 = max(0,y1)
            x2 = min(w,x2)
            y2 = min(h,y2)

            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            found = True

            # Preprocess face
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            test = cv2.resize(face_rgb,(224,224))
            test = test / 255.0
            test = np.expand_dims(test, axis=0)

            pred = model.predict(test, verbose=0)[0][0]

            if pred > 0.45:
                label = "No Mask"
                color = (0,0,255)
                conf = pred * 100
            else:
                label = "Mask"
                color = (0,255,0)
                conf = (1-pred) * 100

            # Draw box and label
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)

            cv2.putText(
                frame,
                f"{label} {conf:.1f}%",
                (x1,y1-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            break

    if not found:
        cv2.putText(frame, "No Face Found", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, "Q = Quit", (20,75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Live Mask Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()