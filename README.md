# ✋ Real-Time ASL Hand Sign Detector

A real-time American Sign Language (ASL) hand sign detection web app built with **MediaPipe**, **OpenCV**, **Flask**, and **SQLite**.

## 🚀 Features

- Real-time hand landmark detection via webcam
- Nearest-neighbour gesture matching against a custom SQLite gesture database
- Rule-based geometry fallback when the database has < 5 distinct signs
- Web-based interface (runs in browser via Flask)

## 🗂️ Project Structure

```
hand-sign-detector/
├── app.py               # Main Flask app & detection logic
├── db_build.py          # Record/train custom hand gestures into gestures.db
├── gestures.db          # SQLite database of stored hand landmark samples
├── hand_landmarker.task # MediaPipe HandLandmarker model file
├── requirements.txt     # Python dependencies
├── setup.py             # Setup script
└── templates/
    └── index.html       # Web UI
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/aakashvardhan26/hand-sign-detector.git
   cd hand-sign-detector
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Usage

1. **Record your hand gestures first:**
   ```bash
   python db_build.py
   ```

2. **Run the app:**
   ```bash
   python app.py
   ```

3. Open your browser and go to `http://localhost:5000`

## 📦 Dependencies

- Flask >= 2.3.0
- OpenCV >= 4.8.0
- MediaPipe >= 0.10.0
- NumPy >= 1.24.0

## 🤝 Contributing

Pull requests are welcome!

## 📄 License

MIT
