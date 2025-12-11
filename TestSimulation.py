# TestSimulation.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import socketio
import eventlet
import numpy as np
from tensorflow.keras.models import load_model
from flask import Flask
import base64
from io import BytesIO
from PIL import Image
import cv2
from utils import preprocess_image

sio = socketio.Server()
app = Flask(__name__)

# --- Tuning Variables ---
maxSpeed = 10.0
# Adjust this value: > 1.0 for more aggressive steering, < 1.0 for less aggressive.
STEERING_SCALE = 1.35 
# ------------------------

def preProcessing(img):
    """
    Accepts RGB image (PIL -> numpy), applies same preprocessing as training.
    """
    return preprocess_image(img)

@sio.on('telemetry')
def telemetry(sid, data):
    if data:
        speed = float(data.get('speed', 0.0))
        imgString = data.get('image')
        image = Image.open(BytesIO(base64.b64decode(imgString)))
        image = np.asarray(image)
        
        # Preprocess and prepare for model
        image = preProcessing(image)
        image = np.array([image])
        
        # Predict steering
        steering_array = model.predict(image)
        
        # Extract scalar steering angle
        if hasattr(steering_array, 'shape'):
            steering = float(steering_array.flatten()[0])
        else:
            steering = float(steering_array)

        # --- APPLY STEERING SCALE HERE ---
        steering *= STEERING_SCALE
        # ---------------------------------
        
        # Simple throttle control
        throttle = 1.0 - speed / maxSpeed
        
        print(f"throttle={throttle:.3f}, steering={steering:.4f}, speed={speed:.2f}")
        sendControl(steering, throttle)
    else:
        sendControl(0.0, 0.0)

@sio.on('connect')
def connect(sid, environ):
    print('Connected to simulator')
    sendControl(0.0, 0.0)

def sendControl(steering, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering),
        'throttle': str(throttle)
    })

if __name__ == "__main__":
    model_path = 'model.h5'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}. Train first with train.py")
    print("Loading model...")
    
    # Custom objects is required for the Lambda layer in your model
    from utils import preprocess_image
    model = load_model(model_path, custom_objects={'preprocess_image': preprocess_image})
    
    print("Model loaded. Starting server on port 4567")
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)