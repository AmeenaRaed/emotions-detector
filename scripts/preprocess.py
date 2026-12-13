import numpy as np

EMOTION_NAMES = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)

def preprocess_data(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    if "pixels" not in df.columns:
        raise ValueError("Dataset must contain a 'pixels' column")

    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    def parse_pixels(value):
        pixels = np.fromstring(value, sep=" ", dtype=np.float32)
        if pixels.size != 48 * 48:
            raise ValueError(f"Expected 2304 pixels per image, got {pixels.size}")
        return pixels.reshape(48, 48, 1) / 255.0

    df["pixels"] = df["pixels"].apply(parse_pixels)

    if 'emotion' in df.columns:
        df['emotion'] = df['emotion'].astype(np.int64)

    return df

# Haar Cascade classifier (for face detection)
def load_face_detector():
    import cv2

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if detector.empty():
        raise RuntimeError("OpenCV could not load its frontal-face Haar cascade")
    return detector

def extract_face_crops(frame, detector):
    import cv2

    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #greyscale
    faces = detector.detectMultiScale(
        grayscale, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    ) # returns (x, y, width, height) -> region around face
    crops = [
        (
            (int(x), int(y), int(width), int(height)),
            cv2.resize(grayscale[y : y + height, x : x + width], (48, 48)),
        )
        for x, y, width, height in faces
    ]
    return grayscale, crops
