import streamlit as st
from final_4 import process_folder, rank_resumes, recognize_emotions, video_to_text

st.title("📂 Resume & Video Analyzer")

folder_path = st.text_input("Enter folder path containing CVs (PDF/TXT):")
user_keywords = st.text_input("Enter keywords (comma-separated):")

if st.button("Analyze Resumes"):
    if folder_path and user_keywords:
        skill_set = {kw.strip().lower() for kw in user_keywords.split(",")}
        results = process_folder(folder_path, skill_set)
        ranked = rank_resumes(results, skill_set)

        st.subheader("Ranked Resumes")
        for rank, (file, score) in enumerate(ranked, start=1):
            st.write(f"{rank}. {file} — Score: {score}")

video_file = st.file_uploader("Upload a video resume (optional)", type=["mp4", "avi", "mov"])

if video_file is not None:
    with open("uploaded_video.mp4", "wb") as f:
        f.write(video_file.read())
    st.subheader("Analyzing Video Resume...")
    emotions = recognize_emotions("uploaded_video.mp4")
    transcript = video_to_text("uploaded_video.mp4", "video_transcript.txt")
    st.text("Detected Emotions:\n" + "\n".join(emotions["emotions_detected"]))
    st.write("**Sentiment Analysis:**", emotions["sentiment_analysis"])
    st.write("**Transcript:**", transcript)
