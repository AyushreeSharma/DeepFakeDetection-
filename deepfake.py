# -----------------------------------------------
# ✅ 1. Install Required Libraries
# -----------------------------------------------
# pip install tensorflow opencv-python-headless Pillow matplotlib

# -----------------------------------------------
# ✅ 2. Import Libraries
# -----------------------------------------------
import os
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.xception import preprocess_input
import matplotlib.pyplot as plt

# -----------------------------------------------
# ✅ 3. Constants and Configuration
# -----------------------------------------------
TIME_STEPS = 30
HEIGHT, WIDTH = 299, 299
MODEL_FILENAME = "COMBINED_best_Phase1.keras"  # Assuming model file is in the same directory

# -----------------------------------------------
# ✅ 4. Model Builder
# -----------------------------------------------
def build_model(lstm_hidden_size=256, num_classes=2, dropout_rate=0.5):
    inputs = layers.Input(shape=(TIME_STEPS, HEIGHT, WIDTH, 3))
    base_model = tf.keras.applications.Xception(weights='imagenet', include_top=False, pooling='avg')
    x = layers.TimeDistributed(base_model)(inputs)
    x = layers.LSTM(lstm_hidden_size)(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    return tf.keras.Model(inputs, outputs)

# -----------------------------------------------
# ✅ 5. Preprocess Individual Image
# -----------------------------------------------
def preprocess_image(image):
    if isinstance(image, Image.Image):
        image = np.array(image)
    image = cv2.resize(image, (WIDTH, HEIGHT))
    return preprocess_input(image)

# -----------------------------------------------
# ✅ 6. Extract Faces from Video using OpenCV
# -----------------------------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_faces_from_video(video_path, num_frames=TIME_STEPS, skip_frames=0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Could not open video file '{video_path}'")
        return None, None
        
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_frames = max(0, min(skip_frames, frame_count - num_frames))
    frame_indices = np.linspace(skip_frames, frame_count - 1, num_frames, dtype=int)

    frames = []

    for idx in range(frame_count):
        success, frame = cap.read()
        if not success:
            break
        if idx in frame_indices:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            if len(faces) > 0:
                x, y, w, h = faces[0]
                face = frame[y:y+h, x:x+w]
                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face_img = Image.fromarray(face_rgb)
                processed_face = preprocess_image(face_img)
                frames.append(processed_face)
            else:
                frames.append(np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32))

            if len(frames) == num_frames:
                break

    cap.release()

    while len(frames) < num_frames:
        frames.append(frames[-1] if frames else np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32))

    return np.expand_dims(np.array(frames), axis=0), frames

# -----------------------------------------------
# ✅ 7. Specify Video File Path
# -----------------------------------------------
# ❗ IMPORTANT: Update this line with the actual path to your video file.
# For example: video_filename = "C:\\Users\\ayush\\Videos\\test_video.mp4"
video_filename = "5.mp4"

# Check if the video file exists
if not os.path.exists(video_filename):
    print(f"❌ Error: Video file not found at '{video_filename}'. Please update the video_filename variable.")
    exit()
print(f"🎥 Using video file: {video_filename}")

# -----------------------------------------------
# ✅ 8. Load Model
# -----------------------------------------------
if not os.path.exists(MODEL_FILENAME):
    print(f"❌ Error: Model file '{MODEL_FILENAME}' not found. Please ensure it's in the correct directory.")
    exit()

try:
    model = build_model()
    model.load_weights(MODEL_FILENAME)
    print(f"✅ Model '{MODEL_FILENAME}' loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# -----------------------------------------------
# ✅ 9. Process Video and Predict
# -----------------------------------------------
video_array, frames = extract_faces_from_video(video_filename)

if video_array is None:
    exit()

if video_array.shape[1] != TIME_STEPS:
    print("❌ Error: Video doesn't contain enough detectable faces for the required time steps.")
    print(f"Found {video_array.shape[1]} faces, but {TIME_STEPS} are required.")
else:
    predictions = model.predict(video_array)
    predicted_class = np.argmax(predictions, axis=1)[0]
    class_names = ['Real', 'Fake']

    print(f"\n✅ Predicted Class: {class_names[predicted_class]}")
    print("\n📊 Class Probabilities:")
    for i, prob in enumerate(predictions[0]):
        print(f"  {class_names[i]}: {prob:.4f}")

    # -----------------------------------------------
    # ✅ 10. Show Extracted Face Frames
    # -----------------------------------------------
    print("\n🖼️ Sample Extracted Face Frames:")
    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    for i in range(5):
        axes[i].imshow((frames[i] + 1) / 2)  # convert from [-1,1] to [0,1]
        axes[i].axis('off')
    plt.show()