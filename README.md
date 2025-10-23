# 🎵 Music Genre Classification

A Python project to classify music genres from audio files using machine learning (MFCC + RandomForest / CNN). Train your own model or predict genres for new audio files quickly.

---

## 🔹 Features

- Train a model on any audio dataset
- Predict genre of new audio files
- Preprocessing with MFCC features
- Optional CLI / app interface for predictions
- Example commands included

---

## 📂 Project Structure

Music-Genre-Classification/
├── app.py # Optional app interface
├── src/
│ ├── train.py # Train the model
│ ├── predict.py # Predict genre
│ └── utils.py # Helper functions
├── examples/USAGE.md # Example commands
├── requirements.txt # Dependencies
├── models/ # Trained models
└── README.md # This file

yaml
Copy code

---

## ⚡ Installation

```bash
Installation
1️⃣ Clone the repository
git clone https://github.com/anchalyadav01/Music-genre-Classification-.git
cd Music-genre-Classification

2️⃣ Check Python version

This project requires Python 3.8+. Check your version:

python --version


If needed, install the latest Python 3 from python.org
.

3️⃣ Create a virtual environment (recommended)

This keeps dependencies isolated:

python -m venv venv


Activate the environment:

Windows:

venv\Scripts\activate


macOS / Linux:

source venv/bin/activate

4️⃣ Upgrade pip

Ensure pip is up-to-date:

pip install --upgrade pip

5️⃣ Install dependencies

Install all required Python packages:

pip install -r requirements.txt


Tip: If you get errors with librosa or numpy, try:

pip install numpy scipy
pip install librosa

6️⃣ Verify installation

Test by running Python:

python


Import libraries:

import numpy
import librosa
import sklearn


If no errors, installation is successful.

🗂 Dataset
Organize audio files by genre:

Copy code
dataset/
├── blues/
├── classical/
└── rock/
GTZAN dataset is not included (copyright). Use your own or download GTZAN separately.

📖 Examples
Check examples/USAGE.md for full commands and usage tips.

🤝 Contributing
Pull requests, issues, or suggestions for improvements are welcome.





