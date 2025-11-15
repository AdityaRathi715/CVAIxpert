
**_🤖 AI-Powered Resume & Video Analyzer_**

**📌 Description**

This project is an AI-powered recruitment assistant designed to streamline the hiring process. It combines resume parsing, skill extraction, ranking, emotion recognition, sentiment analysis, and video transcription into one system with a user-friendly Streamlit web interface.

It enables recruiters to evaluate candidates not only based on technical skills from resumes but also through behavioral insights from video resumes, making the process faster, fairer, and more data-driven.



**✨ Features**

📄 Resume Parsing & Ranking – Extracts candidate details and ranks resumes based on required skills.

🛠 Skill Extraction – Uses NLP (SpaCy) and regex to detect technical and soft skills.

🎥 Video Resume Analysis – Detects facial emotions like happy, sad, fear, neutral, surprise, disgust, angry using a CNN model.

🗣 Speech-to-Text – Converts video audio into text transcripts using Google Speech Recognition.

😀 Sentiment Analysis – Applies NLTK VADER to detect overall sentiment in speech and emotions.

💻 Streamlit Dashboard – Clean, interactive UI for uploading and analyzing resumes and videos.



**⚙️ Tech Stack**

Languages: Python

Libraries/Frameworks: TensorFlow/Keras, OpenCV, NLTK, SpaCy, PDFPlumber, MoviePy, SpeechRecognition, NumPy

Frontend: Streamlit

Other Tools: Regex, Counter, Vader Sentiment Analyzer



**📂 Folder Structure**
project-root/
│── app.py                 # Streamlit frontend
│── final_4.py             # Core backend logic
│── requirements.txt       # Project dependencies
│── models/                # Pre-trained models (JSON/H5 for emotion recognition)
│── resumes/               # Sample resumes (PDF/TXT)
│── outputs/               # Analysis outputs (rankings, transcripts, logs)
│── README.md              # Project documentation
│── venv/                  # Virtual environment (ignored in .gitignore)




**🔧 Installation**

Clone the repository:

git clone _https://github.com/yourusername/ai-resume-analyzer.git_
cd ai-resume-analyzer



_Create and activate a virtual environment:_

python -m venv venv
source venv/bin/activate      # For Linux/Mac
venv\Scripts\activate         # For Windows



_Install dependencies:_

pip install -r requirements.txt



_Download SpaCy model:_

python -m spacy download en_core_web_sm



**🚀 Usage**

Run the Streamlit app:

streamlit run app.py


Upload resumes (PDF/TXT) and optionally video resumes.

View ranked resumes, detected skills, extracted emotions, sentiment scores, and transcripts in the dashboard.



**📊 Example Output**

Ranked resume list with scores

Extracted skills compared with job requirements

Emotion frequency counts from video resumes

Candidate transcript and sentiment analysis



**🤝 Contributing**

Contributions are welcome! Please fork this repository and submit a pull request for any improvements.



**📜 License**

This project is licensed under the MIT License – feel free to use and modify it for your needs.
