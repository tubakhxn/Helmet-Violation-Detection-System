# Helmet Violation Detection System

**Dev/Creator:** tubakhxn

## Overview
This project is an AI-powered helmet violation detection system. It uses computer vision (YOLOv8) to automatically detect people riding motorcycles and checks if they are wearing helmets. If a violation is detected (no helmet), it logs the event and saves annotated images and results.

## Features
- Detects people, motorcycles, and helmets in video streams or files
- Marks riders without helmets in red ("NO HELMET") and those with helmets in green ("HELMET")
- Logs violations with license plate recognition (OCR)
- Outputs annotated video and violation logs

## How It Works
1. The system uses a YOLOv8 model to detect persons, bikes, and helmets frame-by-frame.
2. It checks if each person on a bike is wearing a helmet using bounding box overlap and center checks.
3. If a violation is found, it logs the event and saves a snapshot.

## How to Run
1. Clone or fork this repository.
2. Install requirements (see below).
3. Place your video file in the project directory (e.g., `video.mp4`).
4. Run:
   ```bash
   python main.py --source video.mp4
   ```
5. Output will be saved in the `output/` folder.

## How to Fork
- Click the **Fork** button on GitHub to create your own copy.
- Clone your forked repo:
  ```bash
  git clone https://github.com/YOUR_USERNAME/helmet-violation-detector.git
  ```
- Make changes, push, and create pull requests as needed.

## Requirements
- Python 3.8+
- numpy==1.26.4
- opencv-python
- torch
- ultralytics
- easyocr

Install with:
```bash
pip install -r requirements.txt
```

## Relevant Wikipedia Links
- [Helmet](https://en.wikipedia.org/wiki/Helmet)
- [Motorcycle safety](https://en.wikipedia.org/wiki/Motorcycle_safety)
- [Object detection](https://en.wikipedia.org/wiki/Object_detection)
- [Optical character recognition (OCR)](https://en.wikipedia.org/wiki/Optical_character_recognition)

---

**Project by tubakhxn**
