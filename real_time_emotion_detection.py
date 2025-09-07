import cv2
import numpy as np
from keras.models import load_model
import logging

logger = logging.getLogger(__name__)

class EmotionDetection:
    def __init__(self):
        try:
            self.emotion_labels = ['Angry', 'Happy', 'Sad']
            
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            if self.face_cascade.empty():
                raise ValueError("Failed to load Haar cascade")
            
            self.model = load_model('models/emotion_model_fer2013.h5')
            self.model_input_shape = self.model.input_shape[1:3]
            
            logger.info("Models loaded successfully")
        except Exception as e:
            logger.error(f"Error initializing EmotionDetection: {str(e)}")
            raise

    def detect_emotions(self, frame):
        detected_emotion = None
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

            for (x, y, w, h) in faces:
                try:
                    face_roi = gray[y:y+h, x:x+w]
                    face_roi = cv2.resize(face_roi, self.model_input_shape)
                    face_roi = np.expand_dims(face_roi, axis=-1)
                    face_roi = np.expand_dims(face_roi, axis=0)
                    face_roi = face_roi.astype('float32') / 255.0

                    emotion_prediction = self.model.predict(face_roi)[0]
                    
                    emotion_index = np.argmax(emotion_prediction)
                    detected_emotion = self.emotion_labels[emotion_index]
                    confidence = emotion_prediction[emotion_index]

                    self._draw_emotion_info(frame, x, y, w, h, detected_emotion, confidence, emotion_prediction)
                    
                except Exception as e:
                    logger.error(f"Error processing face: {str(e)}")
                    continue

        except Exception as e:
            logger.error(f"Error in detect_emotions: {str(e)}")
            return frame, None

        return frame, detected_emotion

    def _draw_emotion_info(self, frame, x, y, w, h, emotion, confidence, predictions):
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        emotion_text = f"{emotion} ({confidence*100:.1f}%)"
        cv2.putText(frame, emotion_text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        bar_width = 100
        bar_height = 20
        bar_padding = 5
        
        for i, (label, prob) in enumerate(zip(self.emotion_labels, predictions)):
            cv2.rectangle(frame,
                         (x + w + 10, y + i*(bar_height + bar_padding)),
                         (x + w + 10 + bar_width, y + i*(bar_height + bar_padding) + bar_height),
                         (200, 200, 200), -1)
            
            cv2.rectangle(frame,
                         (x + w + 10, y + i*(bar_height + bar_padding)),
                         (x + w + 10 + int(prob * bar_width), y + i*(bar_height + bar_padding) + bar_height),
                         (0, 0, 255) if label == emotion else (100, 100, 100), -1)
            
            cv2.putText(frame, f"{label}: {prob*100:.1f}%",
                       (x + w + 15, y + i*(bar_height + bar_padding) + int(bar_height*0.7)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)