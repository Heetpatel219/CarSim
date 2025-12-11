# model.py
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, Lambda, Dropout
from tensorflow.keras.layers import MaxPooling2D, Activation
from tensorflow.keras.optimizers import Adam

def nvidia_model(input_shape=(66,200,3), lr=1e-4):
    """
    NVIDIA model architecture for end-to-end driving.
    """
    model = Sequential()
    # Input normalization - already normalized in preprocess but keep Lambda in case
    model.add(Lambda(lambda x: x, input_shape=input_shape))
    model.add(Conv2D(24, (5,5), strides=(2,2), activation='relu'))
    model.add(Conv2D(36, (5,5), strides=(2,2), activation='relu'))
    model.add(Conv2D(48, (5,5), strides=(2,2), activation='relu'))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(Flatten())
    model.add(Dense(100, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(50, activation='relu'))
    model.add(Dropout(0.25))
    model.add(Dense(10, activation='relu'))
    model.add(Dense(1))
    optimizer = Adam(learning_rate=lr)
    model.compile(loss='mse', optimizer=optimizer)
    return model
