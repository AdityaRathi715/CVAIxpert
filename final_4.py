import os
import re
from collections import Counter

# --- Video / Audio / Vision ---
from moviepy.editor import VideoFileClip
import speech_recognition as sr
import cv2
import numpy as np

# --- NLP ---
import spacy
import pdfplumber

# Keras model loader (try both keras and tf.keras for compatibility)
try:
    from keras.models import model_from_json
except Exception:
    from tensorflow.keras.models import model_from_json

# --- NLTK Sentiment ---
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# ------------------ CONFIG ------------------
JSON_FILE_PATH = r"C:\Users\rishi\OneDrive\Desktop\Tutorials\Projects\CVAIexpert-main\emotion recognition\emotiondetector.json"
H5_FILE_PATH   = r"C:\Users\rishi\OneDrive\Desktop\Tutorials\Projects\CVAIexpert-main\emotion recognition\emotiondetector.h5"

# ------------------ SETUP -------------------
# NLTK VADER
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

# spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Emotion model
with open(JSON_FILE_PATH, "r") as json_file:
    model_json = json_file.read()
model = model_from_json(model_json)
model.load_weights(H5_FILE_PATH)

# Haar cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# ------------------ HELPERS -----------------
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

def extract_name(cv_text, doc):
    # Pattern-based (e.g., "Name: John Doe")
    name_pattern = re.search(r"Name[:\-]?\s*(.+)", cv_text, re.IGNORECASE)
    if name_pattern:
        candidate = name_pattern.group(1).strip()
        # stop at the end of the line
        candidate = candidate.splitlines()[0].strip()
        return candidate

    # First line heuristic if it looks like a name
    lines = cv_text.splitlines()
    if lines:
        first_line = lines[0].strip()
        if first_line and all(part.replace('.', '').isalpha() for part in first_line.split()) and len(first_line.split()) >= 2:
            return first_line

    # spaCy PERSON entity
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            tokens = ent.text.split()
            if len(tokens) >= 2 and all(t.isalpha() for t in tokens):
                return ent.text

    return "Name not found"

def extract_email(text):
    email_regex = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    emails = re.findall(email_regex, text)
    return emails if emails else ["Email not found"]

def extract_phone(text):
    # simple 10-13 consecutive digits (adjust if you want separators)
    phone_regex = r'\b\d{10,13}\b'
    phones = re.findall(phone_regex, text)
    return phones if phones else ["Phone number not found"]

def extract_skills(doc, skill_set):
    # Token-level match (simple). You can expand to phrases if needed.
    found_skills = set()
    # Lowercase set once
    skill_set_lower = {s.lower() for s in skill_set}
    for token in doc:
        token_text = token.text.lower()
        if token_text in skill_set_lower:
            found_skills.add(token_text)
    return list(found_skills) if found_skills else ["No skills found"]

def analyze_cv(cv_text, user_skills):
    doc = nlp(cv_text)
    name = extract_name(cv_text, doc)
    emails = extract_email(cv_text)
    phones = extract_phone(cv_text)
    skills = extract_skills(doc, user_skills)
    return {
        "Name": name,
        "Emails": emails,
        "Phone Numbers": phones,
        "Skills Found": skills
    }

def extract_text_from_pdfs(folder_path):
    pdf_text_data = {}
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith('.pdf'):
            pdf_path = os.path.join(folder_path, file_name)
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    text = ""
                    for page in pdf.pages:
                        extracted_text = page.extract_text() or ""
                        text += extracted_text + "\n"
                    if not text.strip():
                        print(f"Warning: {file_name} has no extractable text.")
                    pdf_text_data[file_name] = text
            except Exception as e:
                print(f"Error reading {file_name}: {e}")
    return pdf_text_data

def process_folder(folder_path, user_skills):
    results = {}
    processed_files = set()  # base names only, to avoid double-processing

    # Process TXT files
    for file_name in os.listdir(folder_path):
        if file_name.lower().endswith(".txt"):
            base_name, _ = os.path.splitext(file_name)
            if base_name in processed_files:
                continue
            processed_files.add(base_name)

            file_path = os.path.join(folder_path, file_name)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    cv_text = f.read()
                if not cv_text.strip():
                    print(f"Warning: {file_name} is empty.")
                    continue
                results[file_name] = analyze_cv(cv_text, user_skills)
            except Exception as e:
                print(f"Error reading {file_name}: {e}")

    # Extract from PDFs, save .txt, and analyze
    pdf_text_data = extract_text_from_pdfs(folder_path)
    for pdf_name, content in pdf_text_data.items():
        base_name, _ = os.path.splitext(pdf_name)
        txt_file_path = os.path.join(folder_path, f"{base_name}.txt")

        # Write out the extracted text (even if empty, for traceability)
        try:
            with open(txt_file_path, "w", encoding="utf-8") as f:
                f.write(content or "")
        except Exception as e:
            print(f"Error writing {txt_file_path}: {e}")

        # Avoid re-analyzing if we already handled a .txt with same basename
        if base_name in processed_files:
            continue
        processed_files.add(base_name)

        if content and content.strip():
            results[pdf_name] = analyze_cv(content, user_skills)
        else:
            print(f"Skipped analysis for {pdf_name} due to empty content.")

    return results

def _is_placeholder_list(lst, placeholder):
    """True if list equals [placeholder] case-insensitively."""
    if not isinstance(lst, list):
        return True
    if len(lst) != 1:
        return False
    return lst[0].strip().lower() == placeholder.strip().lower()

def calculate_score(result, required_skills):
    score = 0
    # Case-insensitive skill match
    skills_found = {s.lower() for s in result.get("Skills Found", []) if isinstance(s, str)}
    matching_skills = {req for req in required_skills if req.lower() in skills_found}
    score += len(matching_skills) * 10

    # Name present
    if result.get("Name") and result["Name"] != "Name not found":
        score += 5

    # Emails present (not placeholder)
    emails = result.get("Emails", [])
    if not _is_placeholder_list(emails, "Email not found"):
        score += 5

    # Phone present (not placeholder)
    phones = result.get("Phone Numbers", [])
    if not _is_placeholder_list(phones, "Phone number not found"):
        score += 5

    return score

def rank_resumes(analysis_results, required_skills):
    resume_scores = {}
    for file_name, result in analysis_results.items():
        score = calculate_score(result, required_skills)
        resume_scores[file_name] = score
    ranked_resumes = sorted(resume_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked_resumes

def recognize_emotions(video_file):
    webcam = cv2.VideoCapture(video_file)
    if not webcam.isOpened():
        return {"emotions_detected": "Could not open video.", "sentiment_analysis": {}}

    labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}
    fps = int(webcam.get(cv2.CAP_PROP_FPS)) or 30
    frame_skip = max(int(0.5 * fps), 1)  # analyze one frame every ~0.5s

    emotions_detected = []
    frame_count = 0

    try:
        while True:
            ret, frame = webcam.read()
            if not ret:
                break

            if frame_count % frame_skip == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    face = gray[y:y + h, x:x + w]
                    face = cv2.resize(face, (48, 48))
                    features = extract_features(face)
                    predictions = model.predict(features, verbose=0)
                    predicted_label = labels[int(np.argmax(predictions))]
                    emotions_detected.append(predicted_label)

            frame_count += 1
    finally:
        webcam.release()

    if not emotions_detected:
        return {"emotions_detected": "No faces detected", "sentiment_analysis": {}}

    emotion_counts = Counter(emotions_detected)
    detected_emotions = "\n".join([f"{emotion}: {count} occurrences" for emotion, count in emotion_counts.items()])
    emotion_text = " ".join(emotions_detected)
    sentiment = sia.polarity_scores(emotion_text)

    print("\nDetected Emotions:")
    print(detected_emotions)
    print("\nSentiment Analysis:")
    print(sentiment)

    return {
        "emotions_detected": detected_emotions,
        "sentiment_analysis": sentiment
    }

def video_to_text(video_file, output_text_file):
    audio_file = "temp_audio.wav"
    # Extract audio
    try:
        video = VideoFileClip(video_file)
        video.audio.write_audiofile(audio_file, verbose=False, logger=None)
    except Exception as e:
        return f"Error in extracting audio: {e}"

    recognizer = sr.Recognizer()
    text = ""
    try:
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio_data)
            except sr.UnknownValueError:
                text = "Speech not recognized"
            except sr.RequestError as e:
                text = f"Speech recognition request error: {e}"
    except Exception as e:
        text = f"Error in audio transcription: {e}"
    finally:
        try:
            if os.path.exists(audio_file):
                os.remove(audio_file)
        except Exception as cleanup_err:
            print(f"Warning: Failed to remove audio file. {cleanup_err}")

    # Save transcript if we have anything
    try:
        with open(output_text_file, "w", encoding="utf-8") as f:
            f.write(text or "")
    except Exception as e:
        print(f"Warning: Could not write transcript file: {e}")

    return text

# ------------------ MAIN --------------------
if __name__ == "__main__":
    folder_path = input("Enter the folder path containing CVs (PDFs and/or TXT): ").strip()
    user_keywords = input("Enter the keywords to search for (comma-separated): ").strip()
    # skill set is lowercased later in matching, but keep original here
    skill_set = {keyword.strip() for keyword in user_keywords.split(",") if keyword.strip()}

    if os.path.isdir(folder_path):
        analysis_results = process_folder(folder_path, skill_set)
        ranked_resumes = rank_resumes(analysis_results, skill_set)

        print("\nRanked Resumes:")
        for rank, (file_name, score) in enumerate(ranked_resumes, start=1):
            print(f"{rank}. {file_name} - Score: {score}")

        # Optional: show quick per-file summary
        print("\nSummary (first few entries):")
        for i, (fname, res) in enumerate(analysis_results.items()):
            if i >= 5:
                break
            print(f"- {fname}: {res.get('Name')} | Skills: {', '.join(res.get('Skills Found', []))}")
    else:
        print("Invalid folder path.")

    video_file = input("\nEnter the path of the video resume file (optional - press Enter to skip): ").strip()
    if video_file:
        if os.path.isfile(video_file):
            print("\nAnalyzing Video Resume...")
            emotion_results = recognize_emotions(video_file)
            transcript = video_to_text(video_file, "video_transcript.txt")

            print("\nDetected Emotions:")
            print(emotion_results.get("emotions_detected"))
            print("\nSentiment Analysis:")
            print(emotion_results.get("sentiment_analysis"))
            print("\nTranscribed Text from Video:")
            print(transcript if transcript else "No transcription available.")
        else:
            print("Invalid video file path.")
    else:
        print("Video resume analysis skipped.")
