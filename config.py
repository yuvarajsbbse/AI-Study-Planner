import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

SECRET_KEY = "AIStudyPlanner@2026"

DATABASE = os.path.join(BASE_DIR, "database.db")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {
    "pdf",
    "docx",
    "txt"
}
MAX_FILE_SIZE = 10 * 1024 * 1024