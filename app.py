from flask import Flask, render_template, request
import pickle
import pandas as pd

# ===== Load model and preprocessors =====
with open("cricket_model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]
scaler = saved_data["scaler"]
label_encoder = saved_data["label_encoder"]
ordinal_encoder = saved_data["ordinal_encoder"]
target_encoder = saved_data["target_encoder"]

# ===== Load dataset to populate dropdowns =====
data = pd.read_csv("cricket_next_ball_prediction_dataset.csv")

# Keep only the columns used in training
data = data[["bowler_name", "pitch_condition", "ball_condition", "bowling_speed", "ball_outcome"]]

# Unique values for dropdowns
bowlers = sorted(data["bowler_name"].unique())
pitch_conditions = sorted(data["pitch_condition"].unique())
ball_conditions = sorted(data["ball_condition"].unique())

# ===== Initialize Flask App =====
app = Flask(__name__)

# ===== Homepage =====
@app.route('/')
def home():
    return render_template(
        'index.html',
        bowlers=bowlers,
        pitch_conditions=pitch_conditions,
        ball_conditions=ball_conditions
    )

# ===== Prediction Route =====
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from form
        bowler_name = request.form['bowler_name']
        pitch_condition = request.form['pitch_condition']
        ball_condition = request.form['ball_condition']
        bowling_speed = float(request.form['bowling_speed'])

        # Prepare DataFrame (must match training features)
        new_input = pd.DataFrame([{
            "bowler_name": bowler_name,
            "pitch_condition": pitch_condition,
            "ball_condition": ball_condition,
            "bowling_speed": bowling_speed
        }])

        # Encode categorical features
        new_input["bowler_name"] = label_encoder.transform(new_input["bowler_name"])
        new_input[["pitch_condition", "ball_condition"]] = ordinal_encoder.transform(
            new_input[["pitch_condition", "ball_condition"]]
        )

        # Scale numerical features
        new_input_scaled = scaler.transform(new_input)

        # Make prediction
        predicted_label = model.predict(new_input_scaled)
        predicted_class = target_encoder.inverse_transform(predicted_label)[0]

        return render_template('result.html', predicted_class=predicted_class)

    except Exception as e:
        return render_template('result.html', predicted_class=f"Error: {str(e)}")

# ===== Run App =====
if __name__ == "__main__":
    app.run(debug=True)
