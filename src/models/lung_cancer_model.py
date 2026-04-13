import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import json

CLASSES = [
    "Adenocarcinoma",
    "Large Cell Carcinoma",
    "Normal",
    "Squamous Cell Carcinoma",
]

model = None


class ResNetLungCancer(nn.Module):
    def __init__(self, num_classes=4):
        super(ResNetLungCancer, self).__init__()
        from torchvision.models import resnet50, ResNet50_Weights

        weights = ResNet50_Weights.IMAGENET1K_V1
        self.resnet = resnet50(weights=weights)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.resnet(x)
        return self.fc(x)


def load_classes():
    if os.path.exists("classes.json"):
        with open("classes.json", "r") as f:
            return json.load(f)
    return CLASSES


def load_model():
    global model
    model_path = "models/lung_cancer_detection_model.pth"
    if not os.path.exists(model_path):
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "LungAI",
            "Model",
            "lung_cancer_detection_model.pth",
        )

    if os.path.exists(model_path):
        try:
            num_classes = len(load_classes())
            model = ResNetLungCancer(num_classes=num_classes)
            state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            print(f"Model loaded successfully from {model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            model = None
            return False
    return False


def get_transform():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def preprocess_image(image_path):
    transform = get_transform()
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)


def predict(image_tensor):
    global model
    if model is None:
        load_model()
    if model is None:
        return None

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

        class_idx = predicted.item()
        confidence_score = confidence.item() * 100

        classes = load_classes()
        if class_idx < len(classes):
            predicted_class = classes[class_idx]
        else:
            predicted_class = f"Class {class_idx}"

        all_probs = probabilities[0].tolist()
        all_classes = []
        for i, prob in enumerate(all_probs):
            if i < len(classes):
                all_classes.append(
                    {"class": classes[i], "confidence": round(prob * 100, 2)}
                )

        return {
            "class": predicted_class,
            "confidence": round(confidence_score, 2),
            "all_predictions": all_classes,
        }
