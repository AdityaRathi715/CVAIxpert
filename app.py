
import streamlit as st
import pandas as pd
import tempfile
import os
from final_4 import process_folder, rank_resumes, recognize_emotions, video_to_text

st.set_page_config(page_title="CV AI Expert", layout="wide")
st.title("📂 Resume & Video Analyzer")

# Sidebar inputs
folder_path = st.sidebar.text_input("Folder path containing CVs (PDF/TXT):")
user_keywords = st.sidebar.text_input("Keywords (comma-separated):")
analyze_btn = st.sidebar.button("Analyze Resumes")

left, right = st.columns([2, 1])

# Resume analysis panel (left)
with left:
    if analyze_btn:
        if not folder_path or not user_keywords:
            st.sidebar.error("Please provide both folder path and keywords.")
        elif not os.path.isdir(folder_path):
            st.sidebar.error("Folder path does not exist.")
        else:
            skill_set = {kw.strip().lower() for kw in user_keywords.split(",") if kw.strip()}
            try:
                results = process_folder(folder_path, skill_set)
                ranked = rank_resumes(results, skill_set)
            except Exception as e:
                st.error(f"Error processing resumes: {e}")
                ranked = []
            st.subheader("Ranked Resumes")
            if not ranked:
                st.info("No resumes found or no matches for the provided keywords.")
            else:
                table = [{"Rank": i + 1, "File": os.path.basename(f), "Score": score}
                         for i, (f, score) in enumerate(ranked)]
                st.table(pd.DataFrame(table))
                for i, (path, score) in enumerate(ranked):
                    name = os.path.basename(path)
                    with st.expander(f"{i+1}. {name} — Score: {score}", expanded=False):
                        st.write("Path:", path)
                        try:
                            with open(path, "rb") as fh:
                                data = fh.read()
                            st.download_button("Download Resume", data, file_name=name)
                        except Exception:
                            st.write("Unable to read file for download.")

# Video analysis panel (right)
with right:
    st.subheader("Video Resume (optional)")
    video_file = st.file_uploader("", type=["mp4", "avi", "mov"])
    if video_file is not None:
        suffix = os.path.splitext(video_file.name)[1] or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(video_file.read())
            tmp.flush()
            tmp.close()
            st.video(tmp.name)
            st.info("Analyzing video — this may take a moment.")
            try:
                emotions = recognize_emotions(tmp.name) or {}
                transcript = video_to_text(tmp.name, "video_transcript.txt") or ""
            except Exception as e:
                st.error(f"Video analysis failed: {e}")
                emotions, transcript = {}, ""
            detected = emotions.get("emotions_detected", [])
            sentiment = emotions.get("sentiment_analysis", "N/A")
            st.markdown("*Detected Emotions:* " + (", ".join(detected) if detected else "None detected"))
            st.markdown("*Sentiment Analysis:* " + str(sentiment))
            if transcript:
                st.subheader("Transcript")
                st.text_area("Video Transcript", value=transcript, height=200)
                st.download_button("Download Transcript", transcript, file_name="video_transcript.txt")
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass
