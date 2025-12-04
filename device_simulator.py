import requests
import time
import numpy as np

URL = "http://127.0.0.1:5000/predict"

def generate_safe():
    return np.random.randn(100, 3) * 0.2

def generate_danger():
    return np.random.randn(100, 3) * 1.5

# Send some safe windows
for i in range(5):
    window = generate_safe().tolist()
    payload = {"window": window, "location": "23.02,72.55"}
    r = requests.post(URL, json=payload)
    print("Safe:", r.json())
    time.sleep(1)

# Send a danger window
window = generate_danger().tolist()
payload = {"window": window, "location": "23.02,72.55"}
r = requests.post(URL, json=payload)
print("DANGER:", r.json())
