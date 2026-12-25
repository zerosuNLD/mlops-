# Import Libraries
import os
from pathlib import Path

from dotenv import load_dotenv

# Load the project-level .env regardless of the directory used to start Streamlit.
# Explicit shell environment variables still take precedence.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.getenv("API_KEY", "")
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Pages
PAGES = ["Predict", "Explain", "Drift", "A/B Report", "Registry", "Benchmark"]
