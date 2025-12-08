"""
Test Simulation Script for Self-Driving Car
This script connects to the Unity simulator via Socket.IO and uses the trained model
to predict steering angles in real-time.
"""

import socketio
import eventlet
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow import keras
from data_preprocessing import preprocess_image
import argparse


class CarControl:
    def __init__(self, model_path, speed=9.0):
        """
        Initialize the car control system.
        
        Args:
            model_path: Path to the trained model file
            speed: Target speed for the car
        """
        # Load the trained model
        print(f"Loading model from: {model_path}")
        self.model = keras.models.load_model(model_path)
        print("Model loaded successfully!")
        
        self.speed = speed
        self.sio = socketio.Server()
        self.app = socketio.WSGIApp(self.sio)
        
        # Register event handlers
        self.sio.on('connect', self.on_connect)
        self.sio.on('telemetry', self.on_telemetry)
    
    def on_connect(self, sid, environ):
        """Handle connection event."""
        print("Connected to simulator!")
        self.send_control(0, 0)  # Send initial control
    
    def on_telemetry(self, sid, data):
        """
        Handle telemetry data from simulator.
        Predicts steering angle and sends control commands back.
        """
        if data:
            # Get image from simulator
            image_string = data.get('image', '')
            if not image_string:
                self.send_control(0, 0)
                return
            
            # Decode base64 image
            try:
                image_bytes = base64.b64decode(image_string)
                image = Image.open(BytesIO(image_bytes))
                image = np.asarray(image)
                
                # Convert RGB to BGR for OpenCV
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                
                # Preprocess image
                preprocessed = preprocess_image(image)
                
                # Add batch dimension
                preprocessed = np.expand_dims(preprocessed, axis=0)
                
                # Predict steering angle
                steering_angle = float(self.model.predict(preprocessed, verbose=0)[0][0])
                
                # Clamp steering angle to valid range
                steering_angle = np.clip(steering_angle, -1.0, 1.0)
                
                # Calculate throttle based on speed
                current_speed = float(data.get('speed', 0))
                throttle = 1.0 if current_speed < self.speed else 0.0
                
                # Send control command
                self.send_control(steering_angle, throttle)
                
            except Exception as e:
                print(f"Error processing image: {e}")
                self.send_control(0, 0)
        else:
            # If no data, send stop command
            self.sio.emit('manual', data={}, skip_sid=True)
    
    def send_control(self, steering_angle, throttle):
        """
        Send control commands to the simulator.
        
        Args:
            steering_angle: Steering angle (-1 to 1)
            throttle: Throttle value (0 to 1)
        """
        self.sio.emit(
            "steer",
            data={
                'steering_angle': str(steering_angle),
                'throttle': str(throttle)
            },
            skip_sid=True
        )
    
    def run(self, host='127.0.0.1', port=4567):
        """
        Start the server to communicate with the simulator.
        
        Args:
            host: Host address
            port: Port number (default 4567 for simulator)
        """
        print(f"\nStarting server on {host}:{port}")
        print("Make sure the simulator is running and connected!")
        print("Press Ctrl+C to stop.\n")
        
        try:
            eventlet.wsgi.server(eventlet.listen((host, port)), self.app)
        except KeyboardInterrupt:
            print("\nShutting down server...")


def main():
    parser = argparse.ArgumentParser(description='Test self-driving car model in simulator')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model file (.h5)')
    parser.add_argument('--speed', type=float, default=9.0,
                        help='Target speed for the car')
    parser.add_argument('--host', type=str, default='127.0.0.1',
                        help='Host address')
    parser.add_argument('--port', type=int, default=4567,
                        help='Port number')
    
    args = parser.parse_args()
    
    # Check if model exists
    import os
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    # Set GPU memory growth if using GPU
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as e:
            print(f"GPU configuration warning: {e}")
    
    # Create and run car control
    car_control = CarControl(args.model, args.speed)
    car_control.run(args.host, args.port)


if __name__ == "__main__":
    main()

