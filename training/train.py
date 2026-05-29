import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)
import os
import json

# =========================
# PATHS
# =========================
train_dir = "dataset/train"
val_dir = "dataset/val"

model_save_path = "../backend/model/apparel_model.h5"

# =========================
# SETTINGS
# =========================
img_size = 160          # Faster than 224
batch_size = 16
num_classes = 4
epochs = 30

# =========================
# DATA AUGMENTATION
# =========================
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# =========================
# DATA GENERATORS
# =========================
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True,
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False,
)

# =========================
# SAVE CLASS NAMES
# =========================
class_indices = train_generator.class_indices

idx_to_class = {v: k for k, v in class_indices.items()}

class_names = [idx_to_class[i] for i in range(num_classes)]

with open("class_names.json", "w") as f:
    json.dump(class_names, f)

print("\nClass Names:", class_names)

# =========================
# LOAD PRETRAINED MODEL
# =========================
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(img_size, img_size, 3),
)

# Freeze all layers initially
base_model.trainable = False

# =========================
# CUSTOM CLASSIFIER HEAD
# =========================
x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(128, activation="relu")(x)

x = Dropout(0.5)(x)

predictions = Dense(num_classes, activation="softmax")(x)

model = Model(
    inputs=base_model.input,
    outputs=predictions
)

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    ),

    ModelCheckpoint(
        filepath=model_save_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    ),
]

# =========================
# PHASE 1 - TRAIN HEAD ONLY
# =========================
print("\n=== Phase 1: Training Classifier Head ===")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_phase1 = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=5,
    callbacks=callbacks,
    verbose=1,
)

# =========================
# PHASE 2 - FINE TUNING
# =========================
print("\n=== Phase 2: Fine-Tuning ===")

# Unfreeze model
base_model.trainable = True

# Freeze all layers except last 20
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Recompile with low learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=epochs,
    callbacks=callbacks,
    verbose=1,
)

# =========================
# CREATE SAVE DIRECTORY
# =========================
os.makedirs(
    os.path.dirname(model_save_path),
    exist_ok=True
)

# =========================
# SAVE MODEL
# =========================
model.save(model_save_path)

print(f"\n✅ Model saved to: {model_save_path}")
print("✅ Training Completed Successfully")