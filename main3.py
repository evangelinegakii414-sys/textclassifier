import streamlit as st
import joblib
import re
import string
import traceback
import numpy as np
import pandas as pd
from scipy.sparse import hstack


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Mental Health Linguistic Predictor",
    page_icon="🧠",
    layout="centered"
)


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Clean social-media text before passing it to the TF-IDF
    vectorizer.
    """

    if text is None:
        return ""

    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove @mentions
    text = re.sub(
        r"@\w+",
        " ",
        text
    )

    # Remove HTML tags
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Remove punctuation
    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    # Remove extra whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# LINGUISTIC FEATURE EXTRACTION
# ============================================================

def extract_linguistic_features(text):
    """
    Extract the same linguistic features used during training.
    """

    if text is None:
        text = ""

    text = str(text)

    # Extract words
    words = re.findall(
        r"\b\w+\b",
        text.lower()
    )

    # Extract sentences
    sentences = re.split(
        r"[.!?]+",
        text
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    # Basic counts
    word_count = len(words)
    char_count = len(text)

    sentence_count = max(
        len(sentences),
        1
    )

    # Average word length
    if words:
        avg_word_length = np.mean(
            [len(word) for word in words]
        )
    else:
        avg_word_length = 0.0

    # Average sentence length
    avg_sentence_length = (
        word_count / sentence_count
    )

    # Punctuation-related features
    question_count = text.count("?")
    exclamation_count = text.count("!")

    # Uppercase count
    uppercase_count = sum(
        1
        for character in text
        if character.isupper()
    )

    # First-person words
    first_person_words = {
        "i",
        "me",
        "my",
        "mine",
        "myself"
    }

    first_person_count = sum(
        1
        for word in words
        if word in first_person_words
    )

    # Negative words
    negative_words = {
        "sad",
        "angry",
        "afraid",
        "fear",
        "scared",
        "worried",
        "stress",
        "stressed",
        "hate",
        "pain",
        "hurt",
        "alone",
        "hopeless",
        "terrified",
        "anxious",
        "depressed"
    }

    # Positive words
    positive_words = {
        "happy",
        "good",
        "great",
        "love",
        "hope",
        "better",
        "excited",
        "wonderful",
        "thankful"
    }

    negative_count = sum(
        1
        for word in words
        if word in negative_words
    )

    positive_count = sum(
        1
        for word in words
        if word in positive_words
    )

    # Return features in a fixed order
    return {
        "word_count": word_count,
        "char_count": char_count,
        "sentence_count": sentence_count,
        "avg_word_length": avg_word_length,
        "avg_sentence_length": avg_sentence_length,
        "question_count": question_count,
        "exclamation_count": exclamation_count,
        "uppercase_count": uppercase_count,
        "first_person_count": first_person_count,
        "negative_word_count": negative_count,
        "positive_word_count": positive_count
    }


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_model():
    """
    Load the trained machine-learning artifacts.
    """

    try:
        final_model = joblib.load(
            "final_model.pkl"
        )

        tfidf_vectorizer = joblib.load(
            "tfidf_vectorizer.pkl"
        )

        linguistic_scaler = joblib.load(
            "linguistic_scaler.pkl"
        )

        return (
            final_model,
            tfidf_vectorizer,
            linguistic_scaler
        )

    except FileNotFoundError as e:
        st.error(
            "A required model file could not be found."
        )

        st.code(
            f"Missing file: {e.filename}"
        )

        st.info(
            "Make sure these files are in the same "
            "folder as your Streamlit app:\n\n"
            "• final_model.pkl\n"
            "• tfidf_vectorizer.pkl\n"
            "• linguistic_scaler.pkl"
        )

        st.stop()

    except Exception as e:
        st.error(
            "The trained model could not be loaded."
        )

        st.code(
            f"{type(e).__name__}: {e}"
        )

        st.code(
            traceback.format_exc()
        )

        st.stop()


# ============================================================
# LOAD MODEL COMPONENTS
# ============================================================

final_model, tfidf_vectorizer, linguistic_scaler = load_model()


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(
    "🧠 Mental Health Linguistic Predictor"
)

st.write(
    """
    This application analyzes linguistic patterns in
    social-media text and uses a machine-learning model
    to make a prediction.
    """
)

st.warning(
    """
    **Important:** This application is intended for
    research and screening purposes only. It does not
    provide a clinical diagnosis and should not replace
    assessment by a qualified mental-health professional.
    """
)


# ============================================================
# TEXT INPUT
# ============================================================

st.subheader(
    "Enter Social-Media Text"
)

text = st.text_area(
    "Paste the social-media post below:",
    height=200,
    placeholder="Enter social-media text here..."
)


# ============================================================
# PREDICTION
# ============================================================

if st.button(
    "🔍 Analyse Text",
    type="primary"
):

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if not text or not text.strip():

        st.error(
            "Please enter some text before analysing."
        )

    else:

        try:

            # ------------------------------------------------
            # STEP 1: Clean text
            # ------------------------------------------------

            cleaned_text = clean_text(text)

            if not cleaned_text:

                st.error(
                    "The text contains no usable content "
                    "after cleaning."
                )

                st.stop()


            # ------------------------------------------------
            # STEP 2: TF-IDF features
            # ------------------------------------------------

            text_tfidf = (
                tfidf_vectorizer.transform(
                    [cleaned_text]
                )
            )


            # ------------------------------------------------
            # STEP 3: Linguistic features
            # ------------------------------------------------

            linguistic_features = (
                extract_linguistic_features(
                    cleaned_text
                )
            )

            text_ling = pd.DataFrame(
                [linguistic_features]
            )


            # ------------------------------------------------
            # STEP 4: Scale linguistic features
            # ------------------------------------------------

            text_ling_scaled = (
                linguistic_scaler.transform(
                    text_ling
                )
            )


            # ------------------------------------------------
            # STEP 5: Combine TF-IDF and linguistic features
            # ------------------------------------------------

            text_combined = hstack(
                [
                    text_tfidf,
                    text_ling_scaled
                ]
            )


            # ------------------------------------------------
            # STEP 6: Make prediction
            # ------------------------------------------------

            prediction = (
                final_model.predict(
                    text_combined
                )[0]
            )


            # ------------------------------------------------
            # DISPLAY RESULT
            # ------------------------------------------------

            st.success(
                f"Predicted issue: **{prediction}**"
            )


            # ------------------------------------------------
            # Optional probability
            # ------------------------------------------------

            if hasattr(
                final_model,
                "predict_proba"
            ):

                probabilities = (
                    final_model.predict_proba(
                        text_combined
                    )[0]
                )

                classes = (
                    final_model.classes_
                )

                probability_df = pd.DataFrame(
                    {
                        "Category": classes,
                        "Probability": probabilities
                    }
                )

                probability_df[
                    "Probability"
                ] = (
                    probability_df["Probability"] * 100
                ).round(2)

                st.subheader(
                    "Prediction Probabilities"
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )


        # ====================================================
        # ERROR HANDLING
        # ====================================================

        except Exception as e:

            st.error(
                "An error occurred while analysing "
                "the text."
            )

            st.error(
                f"{type(e).__name__}: {e}"
            )

            with st.expander(
                "Show technical error details"
            ):

                st.code(
                    traceback.format_exc()
                )