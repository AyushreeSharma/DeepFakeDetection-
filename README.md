# 🧠 Deepfake Detection System

A deep learning-based system to detect **manipulated (deepfake) videos** using frame-level analysis and facial feature learning. The goal is to identify whether a video is **real or synthetically generated** using AI-based facial manipulation techniques.

---

## 🚀 Overview

Deepfakes are AI-generated synthetic media that can realistically replace a person's face in videos. This project builds an automated pipeline that:

- Extracts frames from videos
- Detects and crops faces
- Analyzes facial features using deep learning
- Classifies videos as **Real or Fake**

This system is designed for datasets like **FaceForensics++** and **Celeb-DF**.

---

## 🎯 Key Features

- 🎥 Video-to-frame preprocessing pipeline  
- 🧑 Face detection and alignment using OpenCV / Dlib  
- 🧠 Deep learning-based binary classification model  
- 📊 Frame-wise probability aggregation  
- ⚡ Batch prediction support for multiple videos  
- 🔍 Works with standard deepfake datasets  

---

## 🏗️ Tech Stack

- Python 3.x  
- TensorFlow / PyTorch  
- OpenCV  
- NumPy & Pandas  
- Scikit-learn  
- Matplotlib  

---

## 📁 Project Structure



---

## ⚙️ How It Works

1. Input video is uploaded  
2. Video is split into frames using OpenCV  
3. Faces are detected and cropped from frames  
4. Frames are passed into a trained deep learning model  
5. Model outputs probabilities (Real vs Fake)  
6. Final prediction is aggregated across frames  

---

## 🧠 Model Architecture

- CNN-based feature extractor (EfficientNet / Xception optional)  
- Temporal feature learning (optional CNN + LSTM)  
- Fully connected classification head  
- Binary output: Real / Fake  

---

## 📊 Results

| Metric     | Score |
|------------|------|
| Accuracy   | XX%  |
| Precision  | XX%  |
| Recall     | XX%  |
| F1 Score   | XX%  |

> Update these after training on FaceForensics++ / Celeb-DF

---

## 📦 Installation

```bash
git clone https://github.com/your-username/deepfake-detection.git
cd deepfake-detection

pip install -r requirements.txt

