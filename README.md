# 🏋️ AI Fitness Tracker - Computer Vision Exercise Counter

Real-time AI gym assistant that automatically counts exercise repetitions using Google's BlazePose pose estimation model.

## 🎯 Features

- **Real-time Pose Detection**: Uses Google's BlazePose CNN to track 33 body landmarks
- **Automatic Rep Counting**: Intelligent state machine counts repetitions accurately
- **3 Supported Exercises**: Biceps, Pushups, and Deadlifts
- **Live Visualization**: 60 FPS video display with skeleton overlay
- **Smart Filtering**: Prevents false counts with timing and angle thresholds

## 🚀 Quick Start

### Installation

1. Clone the repository:
```bash
git clone https://github.com/aziz16abdellaoui/GYM-EXERCICES-TRACKER.git
cd GYM-EXERCICES-TRACKER
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Usage

Run the GUI application:
```bash
python gui_app.py
```

1. Click **"Select Video File"** to choose your workout video
2. Select exercise type from dropdown (biceps, pushup, deadlift)
3. Click **"Start Processing"** to begin analysis
4. Watch real-time rep counting with skeleton overlay!

## 📊 How It Works

1. **BlazePose Detection**: Extracts 33 3D body landmarks from each video frame
2. **Angle Calculation**: Computes joint angles using vector mathematics
3. **State Machine**: Tracks "up" and "down" states based on angle thresholds
4. **Rep Counting**: Increments counter on valid state transitions with timing filters

## 🛠️ Technology Stack

- **Python 3.11**
- **OpenCV 4.11.0** - Video processing
- **MediaPipe 0.10.21** - BlazePose model
- **NumPy 1.26.4** - Mathematical calculations
- **Pillow 11.2.1** - Image processing
- **Tkinter** - GUI framework

## 📁 Project Structure

```
├── pose_estimator.py      # BlazePose integration
├── angle_calculator.py    # Joint angle calculations
├── exercise_tracker.py    # Rep counting state machine
├── gui_app.py            # Main GUI application
├── requirements.txt      # Dependencies
└── PROJECT_SUMMARY.txt   # Detailed documentation
```

## 🎓 Exercise Specifications

### Biceps
- **Tracks**: Elbow angle (shoulder → elbow → wrist)
- **Down**: Arm extended (160°)
- **Up**: Arm contracted (50°)

### Pushups
- **Tracks**: Elbow angle (shoulder → elbow → wrist)
- **Down**: Elbows bent (90°)
- **Up**: Arms extended (160°)

### Deadlifts
- **Tracks**: Hip angle (shoulder → hip → knee)
- **Down**: Bent forward (155°)
- **Up**: Standing upright (160°)

## 🔬 Key Technical Features

- **State Duration Filtering**: Requires holding positions to prevent false counts
- **Hysteresis-Based Logic**: Separate thresholds for state transitions
- **Bilateral Tracking**: Monitors both sides of body for accuracy
- **60 FPS Display**: High-quality LANCZOS4 interpolation
- **Multi-threaded Processing**: Prevents UI freezing

## 📈 Performance

- Processing Speed: Real-time (25-30 FPS)
- Display Speed: 60 FPS
- Model Accuracy: ~95% landmark detection
- Rep Count Accuracy: >90% with proper camera angles

## ⚠️ Requirements

- Clear side view of person
- Good lighting conditions
- Camera positioned to capture full body

## 🤝 Contributing

Contributions welcome! Feel free to open issues or submit pull requests.

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Developed as a Computer Vision fitness tracking application showcasing practical AI applications in health and fitness technology.

---

**Note**: See `PROJECT_SUMMARY.txt` for comprehensive technical documentation and implementation details.
