"""
Run this once before starting the app.
Downloads the MediaPipe hand landmark model (~7.5MB) and installs dependencies.
"""
import urllib.request
import subprocess
import sys
import os

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_FILE = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def main():
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    if os.path.exists(MODEL_FILE):
        print(f"Model already exists: {MODEL_FILE}")
    else:
        print("Downloading hand_landmarker.task model (~7.5MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE, reporthook=progress)
        print(f"\nModel saved to {MODEL_FILE}")

    print("\nSetup complete! Run with:  python app.py")


def progress(count, block_size, total_size):
    pct = min(count * block_size * 100 // total_size, 100)
    print(f"\r  {pct}%", end="", flush=True)


if __name__ == "__main__":
    main()