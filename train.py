import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# -----------------------
# Paths & Hyperparameters
# -----------------------
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
MODEL_SAVE_PATH = "saved_models/cervical_model.h5"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30

# -----------------------
# Load Datasets (Force RGB)
# -----------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    color_mode="rgb"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False,  # No need to shuffle validation data
    color_mode="rgb"
)

# Guarantee all images are 3-channel RGB
def force_rgb(image, label):
    channels = tf.shape(image)[-1]
    # If 1 channel, convert to RGB
    image = tf.cond(
        tf.equal(channels, 1),
        lambda: tf.image.grayscale_to_rgb(image),
        lambda: image
    )
    # Recompute channels after possible conversion
    channels = tf.shape(image)[-1]
    # If more than 3 channels, keep only first 3
    image = tf.cond(
        tf.greater(channels, 3),
        lambda: image[..., :3],
        lambda: image
    )
    # Ensure image has exactly 3 channels
    image = tf.ensure_shape(image, [None, None, 3])
    return image, label

train_ds = train_ds.map(force_rgb, num_parallel_calls=tf.data.AUTOTUNE)
val_ds = val_ds.map(force_rgb, num_parallel_calls=tf.data.AUTOTUNE)

# Prefetch for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# -----------------------
# Data Augmentation
# -----------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2),
])

# -----------------------
# Model Definition
# -----------------------
base_model = EfficientNetB0(
    include_top=False, 
    input_shape=IMG_SIZE + (3,), 
    weights='imagenet'
)
base_model.trainable = False  # Freeze base model initially

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)  # Binary classification
model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),  # Increased initial learning rate
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

model.summary()

# -----------------------
# Callbacks
# -----------------------
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
callbacks = [
    ModelCheckpoint(
        MODEL_SAVE_PATH, 
        monitor='val_auc', 
        mode='max', 
        save_best_only=True, 
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=3, 
        verbose=1,
        min_lr=1e-7
    ),
    EarlyStopping(
        monitor='val_auc', 
        patience=8,  # Increased patience
        mode='max', 
        verbose=1, 
        restore_best_weights=True
    )
]

# -----------------------
# Initial Training
# -----------------------
print("Starting initial training...")
history = model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=EPOCHS, 
    callbacks=callbacks,
    verbose=1
)

# -----------------------
# Fine-tuning
# -----------------------
print("\nStarting fine-tuning...")
base_model.trainable = True

# Freeze first 150 layers, fine-tune the rest
for layer in base_model.layers[:150]:
    layer.trainable = False

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
)

# Fine-tune for additional epochs
fine_tune_epochs = 30
total_epochs = EPOCHS + fine_tune_epochs

history_fine = model.fit(
    train_ds, 
    validation_data=val_ds, 
    epochs=total_epochs,
    initial_epoch=history.epoch[-1] + 1,  # Continue from last epoch
    callbacks=callbacks,
    verbose=1
)

# -----------------------
# Save Final Model
# -----------------------
model.save(MODEL_SAVE_PATH)
print(f"✅ Model saved to {MODEL_SAVE_PATH}")

# -----------------------
# Evaluation
# -----------------------
print("\nFinal Model Evaluation:")
test_loss, test_accuracy, test_auc = model.evaluate(val_ds, verbose=0)
print(f"Validation Accuracy: {test_accuracy:.4f}")
print(f"Validation AUC: {test_auc:.4f}")