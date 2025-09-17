# train_to_tflite.py
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------------
# Step 0: parameters
# -----------------------------
CSV_PATH = "gym_recommendation.csv"   # your CSV
TF_LITE_OUT = "fitness_recommender.tflite"
LABELS_OUT = "fitness_goal_labels.npy"
SCALER_OUT = "scaler.pkl"
COLUMNS_OUT = "columns.npy"

# -----------------------------
# Step 1: Load CSV
# -----------------------------
df = pd.read_csv(CSV_PATH)

# show what we have
print("Columns in CSV:", df.columns.tolist())
print("Rows:", len(df))

# -----------------------------
# Step 2: Selected features + target
# -----------------------------
# We'll use these input columns (exists in your CSV snippet):
# Sex, Age, Height, Weight, Hypertension, Diabetes, BMI, Level
# Target: Fitness Goal
features = ["Sex", "Age", "Height", "Weight", "Hypertension", "Diabetes", "BMI", "Level"]
target = "Fitness Goal"

# Make sure all required columns exist
missing = [c for c in features + [target] if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in CSV required for training: {missing}")

X = df[features].copy()
y_raw = df[target].copy()

# -----------------------------
# Step 3: Preprocess features
# -----------------------------
# Convert categorical -> dummies
# Categorical columns among features:
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
print("Categorical columns to one-hot:", cat_cols)

X = pd.get_dummies(X, columns=cat_cols, drop_first=False)  # keep all columns for clarity

# Save columns order for inference
np.save(COLUMNS_OUT, X.columns)
print("Saved feature columns ->", COLUMNS_OUT)

# Scale numeric features (fit scaler)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, SCALER_OUT)
print("Saved scaler ->", SCALER_OUT)

# -----------------------------
# Step 4: Encode target labels
# -----------------------------
le = LabelEncoder()
y = le.fit_transform(y_raw)
np.save(LABELS_OUT, le.classes_)
print("Saved label classes ->", LABELS_OUT)
print("Fitness goal classes:", le.classes_)

# -----------------------------
# Step 5: Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print("Train/test sizes:", X_train.shape, X_test.shape)

# -----------------------------
# Step 6: Build model
# -----------------------------
n_classes = len(np.unique(y))
input_dim = X_train.shape[1]

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_dim,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(n_classes, activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# -----------------------------
# Step 7: Train
# -----------------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=40,
    batch_size=16,
    verbose=2
)

# -----------------------------
# Step 8: Evaluate and visualize
# -----------------------------
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix - Fitness Goal")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Optionally: save the training history plot
plt.figure()
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss")
plt.show()

# -----------------------------
# Step 9: Export to TFLite
# -----------------------------
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(TF_LITE_OUT, "wb") as f:
    f.write(tflite_model)
print("Saved TFLite model ->", TF_LITE_OUT)

print("✅ Training pipeline finished. Artifacts saved:")
print(" -", TF_LITE_OUT)
print(" -", LABELS_OUT)
print(" -", SCALER_OUT)
print(" -", COLUMNS_OUT)
