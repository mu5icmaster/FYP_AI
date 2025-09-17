import numpy as np
import joblib
import tensorflow as tf
import pandas as pd

# -----------------------------
# Load trained artifacts safely
# -----------------------------
TFLITE_MODEL_PATH = "fitness_recommender.tflite"
SCALER_PATH = "scaler.pkl"
COLUMNS_PATH = "columns.npy"
LABELS_PATH = "fitness_goal_labels.npy"

try:
    scaler = joblib.load(SCALER_PATH)
    feature_columns = np.load(COLUMNS_PATH, allow_pickle=True)
    label_classes = np.load(LABELS_PATH, allow_pickle=True)
    interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✅ Model and scaler loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model or artifacts: {e}")
    exit(1)

# -----------------------------
# Workout & Diet Recommendations
# -----------------------------
WORKOUT_RECOMMENDATIONS = {
    "Weight Gain": {
        "Beginner": ["Squats - 3x10", "Push-ups - 3x10", "Bench press - 3x8", "Deadlifts - 3x8"],
        "Intermediate": ["Barbell squats - 4x8", "Barbell bench press - 4x8", "Overhead press - 4x8"],
        "Advanced": ["Front squats - 5x6", "Weighted dips - 4x8", "Heavy deadlifts - 4x5"]
    },
    "Weight Loss": {
        "Beginner": ["20 min brisk walk", "Bodyweight squats - 3x10", "Plank - 3x20 sec"],
        "Intermediate": ["30 min HIIT cardio", "Push-ups - 3x15", "Mountain climbers - 3x20 sec"],
        "Advanced": ["45 min HIIT session", "Weighted lunges - 3x12", "Burpee pull-ups - 3x12"]
    },
    "Strength": {
        "Beginner": ["Bodyweight squats - 3x10", "Resistance band rows - 3x12"],
        "Intermediate": ["Barbell squats - 4x8", "Bench press - 4x8"],
        "Advanced": ["Front squats - 4x6", "Barbell overhead press - 4x6"]
    },
    "Muscle Gain": {
        "Beginner": ["Machine chest press - 3x12", "Seated rows - 3x12"],
        "Intermediate": ["Barbell bench press - 4x8", "Squats - 4x8"],
        "Advanced": ["Incline bench press - 5x6", "Heavy barbell rows - 5x6"]
    }
}

DIET_RECOMMENDATIONS = {
    "Weight Gain": "High protein meals: chicken, beef, fish, dairy, legumes. Include calorie-dense foods like nuts and whole grains.",
    "Weight Loss": "Focus on calorie deficit: vegetables, lean proteins, avoid sugary drinks.",
    "Strength": "Balanced macros with emphasis on protein and healthy fats.",
    "Muscle Gain": "High protein + moderate carbs. Include eggs, dairy, lean meats, and post-workout shakes."
}

# -----------------------------
# Input Functions (Safe)
# -----------------------------
def get_float_input(prompt):
    while True:
        value = input(prompt)
        try:
            return float(value)
        except ValueError:
            print("❌ Invalid input. Please enter a number.")

def predict_user_input(user_data_dict):
    user_df = pd.DataFrame([user_data_dict])
    user_encoded = pd.get_dummies(user_df)
    user_encoded = user_encoded.reindex(columns=feature_columns, fill_value=0)
    user_scaled = scaler.transform(user_encoded)

    input_data = np.array(user_scaled, dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])

    predicted_class = np.argmax(predictions, axis=1)[0]
    predicted_label = label_classes[predicted_class]
    return predicted_label, predictions[0]

# -----------------------------
# Real-time User Input Loop
# -----------------------------
while True:
    print("\nEnter user data (or type 'exit' to quit):")
    sex = input("Sex (Male/Female): ")
    if sex.lower() == "exit":
        break

    age = get_float_input("Age: ")
    height = get_float_input("Height (cm): ")
    weight = get_float_input("Weight (kg): ")
    hypertension = int(get_float_input("Hypertension (0=No, 1=Yes): "))
    diabetes = int(get_float_input("Diabetes (0=No, 1=Yes): "))
    bmi = weight / ((height / 100) ** 2)
    level = input("Level (Beginner/Intermediate/Advanced): ")

    user_data = {
        "Sex": sex,
        "Age": age,
        "Height": height,
        "Weight": weight,
        "Hypertension": hypertension,
        "Diabetes": diabetes,
        "BMI": bmi,
        "Level": level
    }

    prediction, probabilities = predict_user_input(user_data)
    print(f"\n🔮 Predicted Fitness Goal: {prediction}")
    print("Probabilities per class:")
    for label, prob in zip(label_classes, probabilities):
        print(f"  {label}: {prob:.4f}")

    print("\n💪 Recommended Workouts:")
    workouts = WORKOUT_RECOMMENDATIONS.get(prediction, {}).get(level, ["No workouts available."])
    for w in workouts:
        print(f" • {w}")

    print("\n🥗 Recommended Diet:")
    print(DIET_RECOMMENDATIONS.get(prediction, "No diet recommendation available."))
