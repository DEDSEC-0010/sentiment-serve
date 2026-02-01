# Vercel Build Script
# This runs during deployment to train the model

import subprocess
import sys

print("Installing dependencies...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

print("Training model...")
subprocess.check_call([sys.executable, "train_model.py"])

print("Build complete!")
