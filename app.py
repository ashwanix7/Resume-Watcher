import nltk
import re
import streamlit as st
import pickle
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import fitz
from io import BytesIO  # For handling in-memory file objects

# loading the models
tfidf = pickle.load(open("tfidf.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))
cat_map = pickle.load(open("cat_map.pkl", "rb"))

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def clean_resume(text):
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    
    # Remove non-alphabetic characters (excluding spaces)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    
    # Convert to lowercase
    text = text.lower()

    # Tokenization (split into words)
    words = text.split()

    # Remove stopwords and apply lemmatization
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    # Join words back to a single string
    cleaned_text = " ".join(words)

    # Remove extra whitespaces
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    # Optionally remove newlines (if any)
    cleaned_text = re.sub(r"\n+", " ", cleaned_text)

    return cleaned_text

# Function to extract text from PDF files using fitz
def extract_text_from_pdf(pdf_file):
    # Read the PDF file content from BytesIO object
    pdf_bytes = pdf_file.read()  # Read as bytes
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")  # Open using 'stream' parameter
    text = ""
    for page in doc:
        text += page.get_text()  # Extract text from each page
    return text

# web app
def main():
    st.title("Resume Screening Application")

    uploaded_file = st.file_uploader("Upload Resume", type=["txt", "pdf"])

    if not uploaded_file:
        st.write("Please upload a resume file")
    else:
        try:
            # For .txt files
            if uploaded_file.type == "text/plain":
                resume_text = uploaded_file.read().decode("utf-8")
            
            # For .pdf files
            elif uploaded_file.type == "application/pdf":
                resume_text = extract_text_from_pdf(uploaded_file)
            
            # Clean the extracted resume text
            cleaned_resume = clean_resume(resume_text)
            st.write("Cleaned Resume Text:")
            st.text_area("Resume Content", cleaned_resume, height=300)
            
            # Predict using the model
            cleaned_resume_embedding = tfidf.transform([cleaned_resume])  # Wrapping in a list
            predicted = model.predict(cleaned_resume_embedding)
            st.write(f"Predicted category: {cat_map[predicted[0]]}")

        except Exception as e:
            st.error(f"Error occurred: {e}")

if __name__ == "__main__":
    main()
