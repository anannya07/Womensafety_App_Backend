import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

# Function to generate synthetic accelerometer/gyroscope windows
def generate_window(label, n_samples=100):
    t = np.linspace(0, 1, n_samples)
    if label == 0:  # normal motion
        x = 0.4*np.sin(2*np.pi*2*t) + 0.05*np.random.randn(n_samples)
        y = 0.4*np.sin(2*np.pi*2*t + 0.5) + 0.05*np.random.randn(n_samples)
        z = 1.0 + 0.03*np.random.randn(n_samples)
    else:  # dangerous motion
        x = 1.5*np.random.randn(n_samples)
        y = 1.5*np.random.randn(n_samples)
        z = 1.5*np.random.randn(n_samples)

    return np.vstack([x, y, z]).T

# Extract features for ML model
def extract_features(window):
    feats = []
    for i in range(3):
        axis = window[:, i]
        feats += [axis.mean(), axis.std(), axis.max(), axis.min(), np.sum(axis**2)]
    return feats

# Train the model
if __name__ == "__main__":
    X, y = [], []

    for _ in range(1200):
        X.append(extract_features(generate_window(0)))
        y.append(0)

    for _ in range(500):
        X.append(extract_features(generate_window(1)))
        y.append(1)

    X = np.array(X)
    y = np.array(y)

    model = RandomForestClassifier(n_estimators=150)
    model.fit(X, y)

    joblib.dump(model, "model.pkl")
    print("Model saved → model.pkl")
