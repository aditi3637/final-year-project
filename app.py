import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
import uuid
import hashlib
import json

from src.models.lung_cancer_model import load_model, preprocess_image, predict
from src.config.settings import Config

app = Flask(__name__, static_folder="static", template_folder="templates")

app.config["UPLOAD_FOLDER"] = Config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)


def load_users():
    if os.path.exists(Config.USERS_FILE):
        with open(Config.USERS_FILE, "r") as f:
            return json.load(f)
    return Config.DEFAULT_USERS


def save_users(users):
    with open(Config.USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


USERS = load_users()


def load_classes():
    if os.path.exists(Config.CLASSES_PATH):
        with open(Config.CLASSES_PATH, "r") as f:
            return json.load(f)
    return Config.DEFAULT_CLASSES


CLASSES = load_classes()


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/register", methods=["POST"])
def register():
    data = request.get_json()
    user_id = data.get("userId", "").strip()
    password = data.get("password", "")
    name = data.get("name", "").strip()
    role = data.get("role", "patient")

    if not user_id or not password or not name:
        return jsonify({"success": False, "message": "All fields are required"}), 400

    if user_id in USERS:
        return jsonify({"success": False, "message": "User ID already exists"}), 400

    USERS[user_id] = {
        "password": hashlib.sha256(password.encode()).hexdigest(),
        "name": name,
        "role": role,
    }
    save_users(USERS)

    return jsonify(
        {"success": True, "message": "Registration successful! Please login."}
    )


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json()
    user_id = data.get("userId", "").strip()
    password = data.get("password", "")
    hashed_password = hashlib.sha256(password.encode()).hexdigest()

    if user_id in USERS and USERS[user_id]["password"] == hashed_password:
        return jsonify(
            {
                "success": True,
                "message": "Login successful",
                "user": {
                    "id": user_id,
                    "name": USERS[user_id]["name"],
                    "role": USERS[user_id]["role"],
                },
            }
        )
    return jsonify({"success": False, "message": "Invalid credentials"}), 401


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"success": False, "message": "No file provided"}), 400

    file = request.files["file"]
    filename = file.filename
    if filename == "":
        return jsonify({"success": False, "message": "No file selected"}), 400

    if file and allowed_file(filename):
        unique_filename = f"{uuid.uuid4().hex}_{secure_filename(filename)}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        file.save(filepath)

        try:
            image_tensor = preprocess_image(filepath)
            result = predict(image_tensor)

            if result:
                return jsonify(
                    {
                        "success": True,
                        "message": "Prediction complete",
                        "result": result,
                        "imageUrl": f"/uploads/{unique_filename}",
                    }
                )
            else:
                return jsonify(
                    {
                        "success": False,
                        "message": "Model not loaded. Please train and save the model first.",
                    }
                ), 500
        except Exception as e:
            return jsonify(
                {"success": False, "message": f"Error processing image: {str(e)}"}
            ), 500

    return jsonify({"success": False, "message": "Invalid file type"}), 400


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    from flask import send_from_directory

    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/static/")
def serve_static(filename):
    from flask import send_from_directory

    return send_from_directory("static", filename)


if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
