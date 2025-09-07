from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, flash, session
import cv2
import os
from real_time_emotion_detection import EmotionDetection
import logging
import threading
from collections import deque
from werkzeug.utils import secure_filename
import numpy as np

app = Flask(__name__)
app.secret_key = 'your-very-secure-secret-key-12345'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB limit

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize emotion detector
try:
    emotion_detector = EmotionDetection()
    logger.info("Emotion detector initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize emotion detector: {str(e)}")
    raise

# Create directories if they don't exist
os.makedirs('emotion_logs', exist_ok=True)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
for emotion in ['happy', 'sad', 'angry']:
    os.makedirs(f'static/music/{emotion}', exist_ok=True)

# Shared data structure for recent emotions
recent_emotions = deque(maxlen=10)
emotion_lock = threading.Lock()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def gen_frames():
    camera = cv2.VideoCapture(0)
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            processed_frame, emotion = emotion_detector.detect_emotions(frame)
            if emotion:
                with emotion_lock:
                    recent_emotions.append(emotion.lower())
            ret, buffer = cv2.imencode('.jpg', processed_frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('mode_selection.html')

@app.route('/manual_mode')
def manual_mode():
    return render_template('manual_input.html')

@app.route('/realtime_mode')
def realtime_mode():
    return render_template('realtime_detection.html')

@app.route('/youtube_suggestion_mode')
def youtube_suggestion_mode():
    return render_template('youtube_suggestions.html')


@app.route('/get_youtube_links')
def get_youtube_links():
    try:
        with emotion_lock:
            emotion = recent_emotions[-1] if recent_emotions else 'happy'

        youtube_links = {
            'happy': [
                {'title': 'Happy - Pharrell Williams', 'url': 'https://www.youtube.com/watch?v=ZbZSe6N_BXs'},
                {'title': 'Best Day of My Life - American Authors', 'url': 'https://www.youtube.com/watch?v=Y66j_BUCBMY'}
            ],
            'sad': [
                {'title': 'Someone Like You - Adele', 'url': 'https://www.youtube.com/watch?v=hLQl3WQQoQ0'},
                {'title': 'Let Her Go - Passenger', 'url': 'https://www.youtube.com/watch?v=RBumgq5yVrA'}
            ],
            'angry': [
                {'title': 'In the End - Linkin Park', 'url': 'https://www.youtube.com/watch?v=eVTXPUF4Oz4'},
                {'title': 'Smells Like Teen Spirit - Nirvana', 'url': 'https://www.youtube.com/watch?v=hTWKbfoikeg'}
            ]
        }

        links = youtube_links.get(emotion.lower(), youtube_links['happy'])

        return jsonify({
            'status': 'success',
            'emotion': emotion.capitalize(),
            'links': links
        })

    except Exception as e:
        logger.error(f"Error fetching YouTube links: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        flash('No file selected', 'danger')
        return redirect(url_for('manual_mode'))

    file = request.files['file']
    
    if file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('manual_mode'))

    if not allowed_file(file.filename):
        flash('Only JPG, JPEG, or PNG files allowed (max 5MB)', 'danger')
        return redirect(url_for('manual_mode'))

    try:
        filename = secure_filename(file.filename)
        if not filename:
            flash('Invalid file name', 'danger')
            return redirect(url_for('manual_mode'))
            
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        if not os.path.exists(filepath):
            flash('Failed to save image', 'danger')
            return redirect(url_for('manual_mode'))

        img = cv2.imread(filepath)
        if img is None:
            flash('Invalid image file', 'danger')
            os.remove(filepath)
            return redirect(url_for('manual_mode'))

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        normalized = resized.astype('float32') / 255.0
        reshaped = np.expand_dims(normalized, axis=(0, -1))
        
        prediction = emotion_detector.model.predict(reshaped)[0]
        emotion_index = np.argmax(prediction)
        emotion = emotion_detector.emotion_labels[emotion_index].lower()
        
        session['upload_message'] = {
            'text': f'Image uploaded successfully! Detected emotion: {emotion.capitalize()}',
            'type': 'success'
        }
        return redirect(url_for('show_results', emotion=emotion, image=filename))

    except Exception as e:
        logger.error(f"Upload error: {str(e)}")
        flash('Error processing image. Please try again.', 'danger')
        return redirect(url_for('manual_mode'))

@app.route('/results')
def show_results():
    emotion = request.args.get('emotion', 'happy')
    image = request.args.get('image', '')
    
    upload_message = session.pop('upload_message', None)
    if upload_message:
        flash(upload_message['text'], upload_message['type'])
    
    return render_template('manual_results.html', emotion=emotion, image=image)

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_current_emotion')
def get_current_emotion():
    try:
        with emotion_lock:
            if recent_emotions:
                emotion = recent_emotions[-1]
                return jsonify({
                    'status': 'success',
                    'emotion': emotion.capitalize(),
                    'emotion_lower': emotion.lower()
                })
        return jsonify({'status': 'no_face'})
    except Exception as e:
        logger.error(f"Error getting current emotion: {str(e)}")
        return jsonify({'status': 'error'})

@app.route('/recommend_music')
def get_music_recommendations():
    try:
        emotion = request.args.get('emotion', 'happy').lower()
        valid_emotions = ['happy', 'sad', 'angry']
        if emotion not in valid_emotions:
            emotion = 'happy'
        
        music_dir = os.path.join('static', 'music', emotion)
        music_files = []
        if os.path.exists(music_dir):
            music_files = [f for f in os.listdir(music_dir) if f.endswith(('.mp3', '.wav', '.ogg'))]
        
        return jsonify({
            'status': 'success',
            'emotion': emotion.capitalize(),
            'music_files': music_files
        })
    except Exception as e:
        logger.error(f"Error getting music recommendations: {str(e)}")
        return jsonify({'status': 'error'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=True)
