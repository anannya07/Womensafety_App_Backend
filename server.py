from flask import Flask, request, jsonify
import numpy as np
import joblib
from twilio.rest import Client

# 🔹 Twilio WhatsApp Setup
TWILIO_SID = ""
TWILIO_AUTH = ""
WHATSAPP_FROM = ""   # Twilio sandbox number
WHATSAPP_TO = ""    # Your WhatsApp number

client = Client(TWILIO_SID, TWILIO_AUTH)

app = Flask(__name__)
model = joblib.load("model.pkl")

# Convert incoming JSON sensor window into features
def extract(window):
    window = np.array(window)
    feats = []
    for i in range(3):
        arr = window[:, i]
        feats += [arr.mean(), arr.std(), arr.max(), arr.min(), np.sum(arr**2)]
    return np.array(feats).reshape(1, -1)

# Send WhatsApp message via Twilio
def send_whatsapp(msg):
    message = client.messages.create(
        from_=WHATSAPP_FROM,
        body=msg,
        to=WHATSAPP_TO
    )
    print("WhatsApp sent:", message.sid)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    window = data["window"]
    loc = data.get("location", "Unknown")

    x = extract(window)
    pred = model.predict(x)[0]

    response = {"prediction": int(pred)}

    if pred == 1:
        alert = f"⚠ SOS ALERT!\nDanger detected!\nLocation: {loc}"
        send_whatsapp(alert)
        response["sos_sent"] = True

    return jsonify(response)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

