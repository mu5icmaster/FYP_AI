# train_diet_to_tflite.py
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH = "gym_recommendation.csv"

df = pd.read_csv(CSV_PATH)

# Features: same as before
features = ["Sex", "Age", "Height", "Weight", "Hypertension", "Diabetes", "BMI", "Level"]
target = "Dietary Recommendation"   # <- change target

X = df[features].copy()
y_raw = df[target].copy()

# One-hot categorical features
X = pd.get_dummies(X, columns=X.select_dtypes(include=["object"]).columns, drop_first=False)

# Save feature columns
np.save("diet_columns.npy", X.columns)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "diet_scaler.pkl")

# Encode diet categories
le = LabelEncoder()
y = le.fit_transform(y_raw)
np.save("diet_labels.npy", le.classes_)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# Build model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(np.unique(y)), activation="softmax")
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=40, batch_size=16, verbose=2)

# Evaluate
y_pred = np.argmax(model.predict(X_test), axis=1)
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues")
plt.show()

# Export to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("diet_recommender.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved diet model -> diet_recommender.tflite")
