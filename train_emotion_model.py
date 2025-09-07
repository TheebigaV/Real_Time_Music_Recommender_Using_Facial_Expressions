import numpy as np
import pandas as pd
import cv2
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from keras.optimizers import Adam
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import os

# Create models directory if not exists
os.makedirs('models', exist_ok=True)

# Load FER2013 dataset from data folder
data = pd.read_csv('data/fer2013.csv')

# Filter only happy (3), sad (4), and angry (0) emotions
data = data[data['emotion'].isin([0, 3, 4])]

# Map emotions to our reduced set (0: Angry, 1: Happy, 2: Sad)
data['emotion'] = data['emotion'].map({0: 0, 3: 1, 4: 2})

# Preprocess data
pixels = data['pixels'].tolist()
width, height = 48, 48
faces = []
for pixel_sequence in pixels:
    face = [int(pixel) for pixel in pixel_sequence.split(' ')]
    face = np.asarray(face).reshape(width, height)
    face = cv2.resize(face.astype('uint8'), (width, height))
    faces.append(face.astype('float32'))

faces = np.asarray(faces)
faces = np.expand_dims(faces, -1)
emotions = pd.get_dummies(data['emotion']).values

# Normalize data
faces = faces / 255.0

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    faces, emotions, test_size=0.1, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, random_state=41)

# Create model
model = Sequential()
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu', input_shape=(48, 48, 1)))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(3, activation='softmax'))  # Only 3 output classes now

# Compile model
model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=0.0001),
    metrics=['accuracy'])

# Train model
model.fit(
    X_train, y_train,
    batch_size=64,
    epochs=50,
    verbose=1,
    validation_data=(X_val, y_val),
    shuffle=True)

# Save model
model.save('models/emotion_model_fer2013.h5')

# Evaluate model
score = model.evaluate(X_test, y_test, verbose=0)
print('Test loss:', score[0])
print('Test accuracy:', score[1])