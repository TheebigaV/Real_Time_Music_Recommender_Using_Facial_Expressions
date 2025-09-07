# Real-Time Music Recommender Using Facial Expressions

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-v4.0+-green.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-v2.0+-orange.svg)
![Flask](https://img.shields.io/badge/Flask-v2.0+-red.svg)

A machine learning-powered web application that detects facial emotions in real-time and recommends music based on the detected mood. The system uses computer vision, deep learning (CNN), and music recommendation algorithms to provide personalized music suggestions.

## 🎯 Features

- **Real-time Emotion Detection**: Live webcam-based facial emotion analysis
- **Manual Image Upload**: Analyze emotions from uploaded photos
- **YouTube Integration**: Curated music recommendations from YouTube
- **Local Music Database**: Support for local music file recommendations
- **Three Emotion Categories**: Happy, Sad, and Angry detection
- **Web-based Interface**: User-friendly Flask web application

## 🏗️ System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Web Camera    │────│  Face Detection  │────│ Emotion Model   │
│   Image Upload  │    │   (OpenCV)       │    │    (CNN)        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Music Rec.    │◄───│  Flask Web App   │────│ Emotion Results │
│  (Local/YouTube)│    │                  │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 📋 Prerequisites

- Python 3.8 or higher
- Webcam for real-time detection
- At least 4GB RAM
- Windows/macOS/Linux

## 🚀 Installation


### Create Virtual Environment (Recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install opencv-python tensorflow flask numpy pandas scikit-learn werkzeug
```

### Download Dataset (For Training)
- Download FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
- Place `fer2013.csv` in the `data/` folder

### Train the Model
```bash
python train_emotion_model.py
```

### Create Required Directories
```bash
mkdir -p static/uploads
mkdir -p static/music/happy
mkdir -p static/music/sad  
mkdir -p static/music/angry
mkdir -p emotion_logs
```

## 📁 Project Structure

```
real-time-music-recommender/
│
├── models/
│   └── emotion_model_fer2013.h5     # Trained CNN model
│
├── data/
│   └── fer2013.csv                  # Training dataset
│
├── static/
│   ├── uploads/                     # User uploaded images
│   └── music/
│       ├── happy/                   # Happy music files (.mp3, .wav)
│       ├── sad/                     # Sad music files
│       └── angry/                   # Angry music files
│
├── templates/                       # HTML templates
│   ├── mode_selection.html
│   ├── manual_input.html
│   ├── realtime_detection.html
│   ├── manual_results.html
│   └── youtube_suggestions.html
│
├── emotion_logs/                    # Application logs
│
├── train_emotion_model.py           # CNN model training script
├── real_time_emotion_detection.py   # Core emotion detection class
├── app.py                          # Main Flask application
├── requirements.txt                # Project dependencies
└── README.md                       # This file
```

## 🎮 Usage

### Starting the Application
```bash
python app.py
```
Navigate to `http://localhost:5000` in your web browser.

### Application Modes

#### 1. Manual Image Upload Mode
1. Click "Manual Mode" on the home page
2. Upload an image file (JPG, JPEG, PNG - max 5MB)
3. View detected emotion and confidence score
4. Get music recommendations based on detected emotion

#### 2. Real-time Detection Mode  
1. Select "Real-time Detection" mode
2. Allow camera access when prompted
3. Position your face within the camera view
4. See live emotion detection with:
   - Bounding box around detected face
   - Emotion label with confidence percentage
   - Real-time probability bars for all emotions

#### 3. YouTube Suggestions Mode
1. Use real-time detection first to capture emotions
2. Navigate to "YouTube Suggestions"
3. Get curated YouTube music links based on recent emotions

## 🧠 Model Details

### CNN Architecture
```
Input Layer:     48x48x1 (Grayscale images)
Conv2D:          64 filters, 3x3 kernel, ReLU
Conv2D:          64 filters, 3x3 kernel, ReLU  
MaxPooling2D:    2x2 pool size
Dropout:         0.25

Conv2D:          128 filters, 3x3 kernel, ReLU
MaxPooling2D:    2x2 pool size
Conv2D:          128 filters, 3x3 kernel, ReLU
MaxPooling2D:    2x2 pool size
Dropout:         0.25

Flatten
Dense:           1024 neurons, ReLU
Dropout:         0.5
Dense:           3 neurons, Softmax (Output)
```

### Training Parameters
- **Dataset**: FER2013 (filtered for Happy, Sad, Angry)
- **Optimizer**: Adam (learning_rate=0.0001)
- **Loss**: Categorical Crossentropy
- **Epochs**: 50
- **Batch Size**: 64
- **Train/Validation/Test**: 80%/10%/10%

## 🎵 Adding Music Files

### Local Music Database
1. Add music files to appropriate emotion folders:
   ```
   static/music/happy/    # Upbeat, joyful songs
   static/music/sad/      # Melancholic, slow songs  
   static/music/angry/    # Intense, energetic songs
   ```
2. Supported formats: MP3, WAV, OGG
3. Files are automatically detected by the application

### YouTube Integration
Edit the `youtube_links` dictionary in `app.py` to add more songs:
```python
youtube_links = {
    'happy': [
        {'title': 'Song Name', 'url': 'https://youtube.com/watch?v=...'}
    ]
}
```

## 🔧 Configuration

### Camera Settings
Modify face detection parameters in `real_time_emotion_detection.py`:
```python
faces = self.face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,      # Adjust for detection sensitivity
    minNeighbors=5,       # Minimum neighbors for detection
    minSize=(30, 30)      # Minimum face size
)
```

### Application Settings
Configure Flask app settings in `app.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB file limit
app.config['UPLOAD_FOLDER'] = 'static/uploads'
```

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| Camera not detected | Check camera permissions and USB connections |
| Model loading error | Ensure `emotion_model_fer2013.h5` exists in `models/` folder |
| Low detection accuracy | Improve lighting, face the camera directly |
| File upload fails | Check file format (JPG/PNG) and size (<5MB) |
| Dependencies error | Update pip: `pip install --upgrade pip` |

### Performance Tips
- **Good Lighting**: Ensure adequate lighting for better face detection
- **Face Position**: Keep face centered and at reasonable distance from camera
- **Browser**: Use Chrome/Firefox for better webcam compatibility
- **System**: Close other applications using camera/microphone

## 📊 Performance Metrics

- **Real-time Processing**: ~15-20 FPS on standard webcam
- **Model Accuracy**: ~75-85% on FER2013 test set
- **Response Time**: <100ms for single image prediction
- **Memory Usage**: ~500MB during real-time detection

## 🚀 Future Enhancements

### Planned Features
- [ ] Additional emotions (Surprise, Fear, Disgust, Neutral)
- [ ] Spotify/Apple Music integration
- [ ] User preference learning
- [ ] Mobile application
- [ ] Emotion history analytics
- [ ] Multi-face detection
- [ ] Voice emotion analysis

### Technical Improvements
- [ ] ResNet/EfficientNet models for better accuracy
- [ ] Real-time model fine-tuning
- [ ] Face alignment preprocessing
- [ ] Cloud deployment (AWS/GCP)
- [ ] RESTful API for external integration


## 📝 Requirements File

Create `requirements.txt`:
```txt
opencv-python==4.8.0.74
tensorflow==2.13.0
flask==2.3.2
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
werkzeug==2.3.6
```

## 👨‍💻 Author

**Your Name**
Theebiga Vicknarajah

## 🙏 Acknowledgments

- FER2013 dataset creators
- OpenCV community
- TensorFlow/Keras documentation
- Flask framework contributors
- All music artists whose songs are recommended

