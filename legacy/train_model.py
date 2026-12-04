from mediapipe_model_maker import gesture_recognizer

# =========================
# CHARGEMENT DATASET
# =========================

data = gesture_recognizer.Dataset.from_folder(
    dirname="dataset"
)

# split train / validation / test
train_data, rest_data = data.split(0.8)
validation_data, test_data = rest_data.split(0.5)

# =========================
# ENTRAINEMENT
# =========================

model = gesture_recognizer.GestureRecognizer.create(
    train_data=train_data,
    validation_data=validation_data
)

# evaluation
loss, acc = model.evaluate(test_data)

print("Accuracy :", acc)

# export
model.export_model(model_name="my_gestures.task")
