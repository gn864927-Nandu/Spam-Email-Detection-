# Spam-Email-Detection

import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Sample dataset
emails = [
    "Win a free prize now",
    "Congratulations you won a lottery",
    "Claim your free gift",
    "Get money fast",
    "Limited offer buy now",
    "Hello how are you",
    "Please attend the meeting",
    "Your assignment is completed",
    "Can we meet tomorrow",
    "Thank you for your help"
]

labels = [
    "Spam", "Spam", "Spam", "Spam", "Spam",
    "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam"
]

# Train model
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB()
)

model.fit(emails, labels)

# Application
st.title("Spam Email Detection")
st.write("Check whether an email is Spam or Not Spam")

email = st.text_area("Enter your email message")

if st.button("Check Email"):
    if email.strip():
        result = model.predict([email])[0]

        if result == "Spam":
            st.error("This is a Spam Email!")
        else:
            st.success("This is Not Spam!")
    else:
        st.warning("Please enter an email message.")

