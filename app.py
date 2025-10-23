import streamlit as st
import os
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.express as px
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder

st.title("🎵 Music Genre Classification with Mel Spectrogram")

# ----------------- Step 1: Train or load model -----------------
if 'model' not in st.session_state:
    st.write("Training model on sample dataset...")

    # Make sure you have dataset folder structure:
    # dataset/<genre>/<audio files>.wav
    dataset_path = "dataset"  # replace with your dataset path

    X = []
    y = []

    if os.path.exists(dataset_path):
        for genre in os.listdir(dataset_path):
            genre_folder = os.path.join(dataset_path, genre)
            if os.path.isdir(genre_folder):
                for file in os.listdir(genre_folder):
                    if file.endswith(".wav"):
                        file_path = os.path.join(genre_folder, file)
                        y_audio, sr = librosa.load(file_path, duration=30)
                        mfccs = np.mean(librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40).T, axis=0)
                        X.append(mfccs)
                        y.append(genre)

        X = np.array(X)
        y = np.array(y)

        # Encode labels
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        # Train KNN
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X, y_encoded)

        # Save in session state
        st.session_state.model = model
        st.session_state.le = le

        st.success("Model trained successfully!")

    else:
        st.warning("Dataset folder not found! Only dummy predictions will be used.")
        # Dummy genres for demo
        st.session_state.model = None
        st.session_state.le = LabelEncoder()
        st.session_state.le.fit(['blues','classical','country','disco','hiphop','jazz','metal','pop','reggae','rock'])

# ----------------- Step 2: Upload audio files -----------------
uploaded_files = st.file_uploader("Upload WAV files", type=["wav"], accept_multiple_files=True)

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.subheader(f"File: {uploaded_file.name}")

        # Load audio
        y_audio, sr = librosa.load(uploaded_file, duration=30)

        # ----------------- Mel Spectrogram -----------------
        st.write("Mel Spectrogram:")
        S = librosa.feature.melspectrogram(y=y_audio, sr=sr, n_mels=128)
        S_dB = librosa.power_to_db(S, ref=np.max)
        fig, ax = plt.subplots(figsize=(8, 4))
        img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax)
        fig.colorbar(img, ax=ax, format='%+2.0f dB')
        ax.set_title("Mel Spectrogram")
        st.pyplot(fig)

        # ----------------- Feature Extraction for Prediction -----------------
        mfccs = np.mean(librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=40).T, axis=0).reshape(1, -1)

        # ----------------- Prediction -----------------
        if st.session_state.model is not None:
            probs = st.session_state.model.predict_proba(mfccs)[0]
            pred_index = np.argmax(probs)
            predicted_genre = st.session_state.le.inverse_transform([pred_index])[0]
        else:
            # Dummy probabilities if no dataset
            probs = np.random.rand(len(st.session_state.le.classes_))
            probs = probs / probs.sum()
            predicted_genre = st.session_state.le.classes_[np.argmax(probs)]

        st.write(f"**Predicted Genre:** {predicted_genre}")

        # ----------------- Interactive Plotly Bar Chart -----------------
        prob_df = pd.DataFrame({
            "Genre": st.session_state.le.classes_,
            "Probability": probs
        })

        fig2 = px.bar(prob_df, x="Genre", y="Probability", text="Probability",
                      title="Genre Probabilities")
        st.plotly_chart(fig2)

    # ----------------- Downloadable CSV -----------------
    predictions_list = []
    for uploaded_file in uploaded_files:
        predictions_list.append({
            "File": uploaded_file.name,
            "Predicted Genre": predicted_genre,
            **{genre: round(prob,4) for genre, prob in zip(st.session_state.le.classes_, probs)}
        })
    df = pd.DataFrame(predictions_list)
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download Prediction Report as CSV",
        data=csv,
        file_name="genre_predictions.csv",
        mime="text/csv"
    )
