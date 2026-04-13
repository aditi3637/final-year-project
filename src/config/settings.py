import os


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "lung-cancer-detection-secret-key")

    UPLOAD_FOLDER = "uploads"
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "dcm"}

    MODEL_PATH = "models/lung_cancer_detection_model.pth"
    CLASSES_PATH = "classes.json"
    USERS_FILE = "users.json"

    IMAGE_SIZE = (224, 224)
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    DEFAULT_CLASSES = ["Adenocarcinoma", "Normal", "Squamous Cell Carcinoma"]

    DEFAULT_USERS = {
        "admin": {
            "password": "admin123",
            "name": "Administrator",
            "role": "admin",
        },
        "doctor1": {
            "password": "doc123",
            "name": "Dr. Smith",
            "role": "doctor",
        },
        "patient001": {
            "password": "patient123",
            "name": "John Doe",
            "role": "patient",
        },
    }
