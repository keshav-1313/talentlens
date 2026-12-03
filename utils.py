"""
TalentLens AI — Core Processing and Machine Learning Utilities.

Provides text preprocessing, feature extraction, model artifact loading,
vector similarity evaluation, and document text metrics analysis.
"""

import os

# Limit CPU thread usage in ML libraries
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import pickle
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity


nltk.download('stopwords', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STOPWORDS = set(stopwords.words('english'))


def clean_resume(text):
    """Normalize and vectorize text data.

    Applies text cleaning pipeline: regex normalization, URL/handle removal,
    punctuation stripping, lowercase conversion, and English stopword filtering.
    """
    text = str(text)

    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'\b(?:RT|cc)\b', ' ', text)
    text = re.sub(r'#\S+', ' ', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[^\x00-\x7f]', ' ', text)
    text = re.sub(r'[%s]' % re.escape('!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'), ' ', text)
    text = re.sub(r'\s+', ' ', text)

    text = text.lower().strip()
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]

    return ' '.join(tokens)


def extract_resume_metrics(raw_text):
    """Compute document text statistics for candidate insights."""
    words = raw_text.split()
    word_count = len(words)
    char_count = len(raw_text)
    # Average reading speed: 200 words per minute
    est_read_time_sec = max(15, int((word_count / 200.0) * 60))

    # Basic section detection heuristics
    has_summary = bool(re.search(r'summary|profile|objective|about', raw_text, re.IGNORECASE))
    has_experience = bool(re.search(r'experience|employment|work history|projects', raw_text, re.IGNORECASE))
    has_education = bool(re.search(r'education|degree|university|college|academic', raw_text, re.IGNORECASE))
    has_skills = bool(re.search(r'skills|technologies|proficiencies|competencies', raw_text, re.IGNORECASE))

    completeness_score = sum([has_summary, has_experience, has_education, has_skills]) * 25

    return {
        'word_count': word_count,
        'char_count': char_count,
        'read_time_seconds': est_read_time_sec,
        'read_time_display': f"{est_read_time_sec // 60}m {est_read_time_sec % 60}s" if est_read_time_sec >= 60 else f"{est_read_time_sec}s",
        'completeness_score': completeness_score,
        'sections_detected': {
            'Summary': has_summary,
            'Experience': has_experience,
            'Education': has_education,
            'Skills': has_skills
        }
    }


def _load_artifact(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact {filename} missing at path {path}.")
    with open(path, 'rb') as f:
        return pickle.load(f)


clf = None
tfidf = None
encoder = None

for _filename in ('clf.pkl', 'tfidf.pkl', 'encoder.pkl'):
    try:
        artifact = _load_artifact(_filename)
    except Exception:
        artifact = None

    if _filename == 'clf.pkl':
        clf = artifact
    elif _filename == 'tfidf.pkl':
        tfidf = artifact
    elif _filename == 'encoder.pkl':
        encoder = artifact


def is_model_ready():
    """Verify that all classification model artifacts are loaded."""
    return clf is not None and tfidf is not None and encoder is not None


def predict_category(raw_resume_text):
    """Predict candidate job category from raw resume text using LinearSVC."""
    if not is_model_ready():
        raise RuntimeError('Model artifacts are unavailable.')

    cleaned = clean_resume(raw_resume_text)
    features = tfidf.transform([cleaned])
    predicted_label = clf.predict(features)[0]
    return encoder.inverse_transform([predicted_label])[0]



@lru_cache(maxsize=1)
def _load_semantic_model(model_name):
    try:
        # Import only when semantic matching is requested
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            model_name,
            device="cpu"
        )

    except Exception as error:
        raise RuntimeError(
            f"Unable to load semantic model '{model_name}'. "
            "Check your internet connection and model access."
        ) from error
    


def match_score(resume_text, jd_text):
    """Calculate SBERT semantic cosine similarity (0-100%) for a resume and job description."""
    if not resume_text or not resume_text.strip() or not jd_text or not jd_text.strip():
        return 0.0

    model_name = os.environ.get(
        'SENTENCE_TRANSFORMER_MODEL',
        'sentence-transformers/all-MiniLM-L6-v2',
    )
    model = _load_semantic_model(model_name)
    try:
        embeddings = model.encode(
            [resume_text, jd_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarity = cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1),
        )[0][0]
    except Exception as error:
        raise RuntimeError('Unable to generate semantic similarity embeddings.') from error

    return round(max(0.0, min(float(similarity), 1.0)) * 100, 2)

