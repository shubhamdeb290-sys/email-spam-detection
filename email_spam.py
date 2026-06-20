import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample training dataset
data = {
    "email": [
        "Meeting scheduled at 10 AM tomorrow",
        "Your invoice for last month is attached",
        "Congratulations! You won a lottery, click here",
        "Get cheap loans instantly, apply now",
        "Project report submission deadline is Friday",
        "Exclusive offer!!! Buy now and save 50%"
    ],
    "label": ["ham", "ham", "spam", "spam", "ham", "spam"]
}

df = pd.DataFrame(data)

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

model = MultinomialNB()
model.fit(X, y)

# Streamlit UI
st.title("📧 Email Spam Detection App")

st.write("Paste an email message below. The app will classify it as **HAM** (Inbox) or **SPAM** (Spam Folder).")

email_input = st.text_area("Enter email text:")

if st.button("Classify Email"):
    if email_input.strip() != "":
        X_new = vectorizer.transform([email_input])
        prediction = model.predict(X_new)[0]

        if prediction == "ham":
            st.success(f"📥 Inbox\n\n**Original Email:** {email_input}\n\n**Classification:** HAM")
        else:
            st.error(f"🗑️ Spam Folder\n\n**Original Email:** {email_input}\n\n**Classification:** SPAM")
if __name__ == "__main__":
    import os
    os.system("streamlit run email spam.py")
    
