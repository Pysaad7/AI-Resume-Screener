import streamlit as st
import pandas as pd
import PyPDF2
import re
import os
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Configuration & Styling ---
st.set_page_config(page_title="AI Resume Smart Ranker", layout="wide", page_icon="🎯")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3em; background-color: #007bff; color: white; font-weight: bold; }
    .stDataFrame { border-radius: 10px; }
    css-1v0mbdj { border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    </style>
    """, unsafe_allow_html=True)

# --- Logic Functions ---

# 1. Skill Database
SKILLS_DB = [
    'python', 'django', 'flask', 'mysql', 'sql', 'html', 'css', 'javascript', 
    'rest api', 'git', 'github', 'aws', 'docker', 'blockchain', 'machine learning',
    'pandas', 'numpy', 'scikit-learn', 'react', 'node.js', 'automation'
]

# 2. Text Extraction
def extract_text_from_pdf(file):
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            content = page.extract_text()
            if content:
                text += content
        return text
    except Exception as e:
        return f"Error: {str(e)}"

# 3. Text Cleaning
def clean_text(text):
    text = re.sub(r'http\S+\s*', ' ', text)  # URLs
    text = re.sub(r'[#@$%^&*()\[\]{};:,.<>?/\|`~-]', ' ', text)  # Symbols
    text = re.sub(r'\s+', ' ', text).strip()  # Extra spaces
    return text.lower()

# 4. Skill Extraction
def get_found_skills(text):
    text_lower = text.lower()
    found = [skill for skill in SKILLS_DB if skill in text_lower]
    return list(set(found))

# 5. Matching Score (ML Logic)
def calculate_match_score(resume_text, jd_text):
    if not resume_text or not jd_text:
        return 0.0
    text_list = [resume_text, jd_text]
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(text_list)
    match_percentage = cosine_similarity(count_matrix)[0][1] * 100
    return round(match_percentage, 2)

# --- UI Layout ---

st.title("🤖 AI Smart Resume Screening System")
st.write("Upload multiple resumes and match them against a Job Description using AI.")

# Sidebar
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/942/942799.png", width=100)
st.sidebar.header("📋 Job Setup")

default_jd = "Looking for a Python Developer with experience in Django, Flask, and MySQL. Knowledge of REST APIs and Git is required."
jd_input = st.sidebar.text_area("Job Description:", value=default_jd, height=250)

st.sidebar.divider()
st.sidebar.header("🎯 Settings")
threshold = st.sidebar.slider("Minimum Match Score (%)", 0, 100, 30)

# Main Section
st.header("📤 Upload Section")
uploaded_files = st.file_uploader("Upload Candidates' Resumes (PDF Only)", type="pdf", accept_multiple_files=True)

if st.button("🚀 Analyze & Rank Resumes"):
    if not jd_input or not uploaded_files:
        st.error("Please provide both a Job Description and at least one Resume!")
    else:
        results = []
        progress_bar = st.progress(0)
        
        for i, file in enumerate(uploaded_files):
            # Process
            raw_text = extract_text_from_pdf(file)
            cleaned_resume = clean_text(raw_text)
            cleaned_jd = clean_text(jd_input)
            
            # Analysis
            score = calculate_match_score(cleaned_resume, cleaned_jd)
            skills = get_found_skills(raw_text)
            email = re.findall(r'[a-z0-9\.\-+_]+@[a-z0-9\.\-+_]+\.[a-z]+', raw_text.lower())
            exp_mention = "Yes" if "experience" in raw_text.lower() or "intern" in raw_text.lower() else "No"
            
            results.append({
                "Candidate": file.name,
                "Email": email[0] if email else "Not Found",
                "Score": score,
                "Skills Found": ", ".join(skills),
                "Experience": exp_mention,
                "RawText": raw_text
            })
            progress_bar.progress((i + 1) / len(uploaded_files))
            
        # Create DataFrame
        df = pd.DataFrame(results).sort_values(by="Score", ascending=False)
        filtered_df = df[df["Score"] >= threshold]

        # Metrics
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Processed", len(uploaded_files))
        m2.metric("Shortlisted", len(filtered_df))
        m3.metric("Highest Match", f"{df['Score'].max()}%")

        # Visualization and Table
        col1, col2 = st.columns([1.2, 0.8])
        
        with col1:
            st.subheader("📊 Ranking Table")
            st.dataframe(filtered_df[["Candidate", "Score", "Skills Found", "Experience"]], use_container_width=True)
            
            # Export Option
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Report (CSV)", csv, "rankings.csv", "text/csv")
            
        with col2:
            st.subheader("📈 Visualization")
            fig = px.bar(filtered_df, x="Score", y="Candidate", orientation='h', 
                         color="Score", color_continuous_scale='Blues', title="Candidate Scores")
            st.plotly_chart(fig, use_container_width=True)

        # Deep Dive
        st.divider()
        st.subheader("🔍 Individual Candidate Deep-Dive")
        selected = st.selectbox("Select Candidate to View Full Details:", df["Candidate"].tolist())
        c_data = df[df["Candidate"] == selected].iloc[0]
        
        t1, t2 = st.tabs(["Highlights", "Resume Full Text"])
        with t1:
            st.success(f"**Contact Email:** {c_data['Email']}")
            st.info(f"**Skills Detected:** {c_data['Skills Found']}")
            st.warning(f"**Experience Mentioned:** {c_data['Experience']}")
        with t2:
            st.text_area("Full Extracted Content:", c_data['RawText'], height=400)

st.sidebar.info("Tip: Adjust the slider to filter candidates based on match percentage.")