import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization, Flatten, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import seaborn as sns
import csv

IMG_SIZE = 64
NUM_CLASSES = 10
TEST_SIZE = 0.2
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.6
KERNEL_REG = 1e-3
PATIENCE_EARLY_STOP = 7
PATIENCE_LR = 3
MIN_LR = 1e-6
FILTERS = [8, 16, 32]
ROTATION_RANGE = 15
WIDTH_SHIFT = 0.1
HEIGHT_SHIFT = 0.1
ZOOM_RANGE = 0.1

data_path = "./Refined Dataset"
X = np.load(os.path.join(data_path, "X.npy"))
Y = np.load(os.path.join(data_path, "Y.npy"))

print("X shape:", X.shape)
print("Y shape:", Y.shape)

def visualize_one_per_class(X, Y, num_classes=10):
    fig, axes = plt.subplots(2, 5, figsize=(10, 5))
    axes = axes.ravel()
    for digit in range(num_classes):
        idxs = np.where(np.argmax(Y, axis=1) == digit)[0]
        if len(idxs) > 0:
            img = X[idxs[0]].squeeze()
            axes[digit].imshow(img, cmap="gray")
            axes[digit].set_title(f"Label {digit}")
            axes[digit].axis("off")
        else:
            axes[digit].set_title(f"{digit} (none)")
            axes[digit].axis("off")
    plt.tight_layout()
    plt.show()

X = X.astype("float32") / 255.0
if X.ndim == 3:
    X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=TEST_SIZE, random_state=42, shuffle=True, stratify=Y
)

visualize_one_per_class(X_train, Y_train, num_classes=NUM_CLASSES)

datagen = ImageDataGenerator(
    rotation_range=ROTATION_RANGE,
    width_shift_range=WIDTH_SHIFT,
    height_shift_range=HEIGHT_SHIFT,
    zoom_range=ZOOM_RANGE
)
datagen.fit(X_train)

model = Sequential([
    Conv2D(FILTERS[0], (3,3), activation='relu', input_shape=(IMG_SIZE,IMG_SIZE,1),
           padding='same', kernel_regularizer=l2(KERNEL_REG)),
    MaxPooling2D((2,2)),
    BatchNormalization(),

    Conv2D(FILTERS[1], (3,3), activation='relu', padding='same', kernel_regularizer=l2(KERNEL_REG)),
    MaxPooling2D((2,2)),
    BatchNormalization(),

    Conv2D(FILTERS[2], (3,3), activation='relu', padding='same', kernel_regularizer=l2(KERNEL_REG)),
    MaxPooling2D((2,2)),
    BatchNormalization(),

    Flatten(),
    Dense(64, activation='relu', kernel_regularizer=l2(KERNEL_REG)),
    Dropout(DROPOUT_RATE),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=PATIENCE_EARLY_STOP, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=PATIENCE_LR, min_lr=MIN_LR, verbose=1)

history = model.fit(
    datagen.flow(X_train, Y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_test, Y_test),
    callbacks=[early_stop, reduce_lr],
    verbose=2
)

test_loss, test_acc = model.evaluate(X_test, Y_test, verbose=2)
print("Test accuracy:", test_acc)

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(Y_test, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

print(classification_report(y_true, y_pred_classes))

roc_auc = roc_auc_score(Y_test, y_pred, multi_class="ovr")
print("ROC-AUC:", roc_auc)

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

results_file = "Results.csv"
header = [
    "Filters", "Dropout", "LR", "Batch", "Epochs",
    "Stopped_Epoch", "Best_Val_Acc", "Best_Val_Loss",
    "Test_Acc", "ROC_AUC"
]

best_val_acc = max(history.history["val_accuracy"])
best_val_loss = min(history.history["val_loss"])
stopped_epoch = len(history.history["accuracy"])

if not os.path.exists(results_file):
    with open(results_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

with open(results_file, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        FILTERS, DROPOUT_RATE, LEARNING_RATE, BATCH_SIZE, EPOCHS,
        stopped_epoch, best_val_acc, best_val_loss,
        test_acc, roc_auc
    ])

print("Results saved to", results_file)
