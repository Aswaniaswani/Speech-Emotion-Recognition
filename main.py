
import librosa
import numpy as np
import pandas as pd
from pathlib import Path

# Dataset and output paths
dataset_path = Path("dataset")
output_path = Path("output")
output_path.mkdir(exist_ok=True)

# Emotion mapping for RAVDESS
emotion_mapping = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Find all WAV files
audio_files = sorted(dataset_path.glob("**/*.wav"))

print("Total audio files found:", len(audio_files))

all_rows = []

# Process every audio file
for index, file_path in enumerate(audio_files, start=1):

    try:
        # Load audio at 22050 Hz
        audio, sample_rate = librosa.load(file_path, sr=22050)

        # Remove silence
        audio, _ = librosa.effects.trim(audio, top_db=25)

        # Make every audio file exactly 3 seconds
        target_length = 3 * sample_rate

        if len(audio) > target_length:
            audio = audio[:target_length]
        else:
            audio = np.pad(
                audio,
                (0, target_length - len(audio))
            )

        # Feature extraction
        mfcc = librosa.feature.mfcc(
            y=audio, sr=sample_rate, n_mfcc=40
        )

        chroma = librosa.feature.chroma_stft(
            y=audio, sr=sample_rate
        )

        zcr = librosa.feature.zero_crossing_rate(y=audio)

        mel = librosa.feature.melspectrogram(
            y=audio, sr=sample_rate, n_mels=64
        )

        # Calculate mean and standard deviation
        features = np.concatenate([
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
            np.mean(chroma, axis=1),
            np.std(chroma, axis=1),
            np.mean(zcr, axis=1),
            np.std(zcr, axis=1),
            np.mean(mel, axis=1),
            np.std(mel, axis=1)
        ])

        # Extract emotion and actor ID from filename
        parts = file_path.stem.split("-")

        emotion_code = parts[2]
        actor_id = int(parts[6])

        emotion = emotion_mapping[emotion_code]

        # Store features and labels
        row = {
            f"feature_{i+1}": value
            for i, value in enumerate(features)
        }

        row["emotion"] = emotion
        row["actor_id"] = actor_id

        row["filename"] = file_path.name

        all_rows.append(row)

        print(f"Processed {index}/{len(audio_files)}: {file_path.name}")

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# Create final dataset
df = pd.DataFrame(all_rows)

# Save CSV file
csv_file = output_path / "feature_dataset.csv"
df.to_csv(csv_file, index=False)

print("\nFeature Extraction Completed!")
print("Successfully processed:", len(all_rows))
print("Dataset Shape:", df.shape)
print("CSV saved at:", csv_file)
print("\nEmotion Distribution:")
print(df["emotion"].value_counts())
