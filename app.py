
import os
from dotenv import load_dotenv

load_dotenv()  # Load GROQ_API_KEY and FLASK_SECRET_KEY from .env

from flask import Flask, render_template, request, redirect, url_for, flash

from utils import predict_category, match_score, is_model_ready, extract_resume_metrics
from file_extract import extract_text_from_file, allowed_file
from ai_analysis import analyze_resume

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'talentlens-secret-key-2026')

# Calibrated match similarity score thresholds
STRONG_MATCH_THRESHOLD = 25
PARTIAL_MATCH_THRESHOLD = 12


def score_verdict(score):
    """Categorize cosine-similarity match percentage into qualitative level."""
    if score >= STRONG_MATCH_THRESHOLD:
        return 'Strong Fit', 'high'
    if score >= PARTIAL_MATCH_THRESHOLD:
        return 'Moderate Fit', 'medium'
    return 'Low Fit', 'low'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/predict', methods=['POST'])
def predict():
    if not is_model_ready():
        flash('Model classification artifacts (clf.pkl, tfidf.pkl, encoder.pkl) are currently offline. Please check model setup.')
        return redirect(url_for('index'))

    uploaded_file = request.files.get('resume_file')
    jd_text = request.form.get('jd_text', '').strip()

    if not uploaded_file or not uploaded_file.filename:
        flash('Please select a valid resume file (PDF or DOCX format) to evaluate.')
        return redirect(url_for('index'))

    if not allowed_file(uploaded_file.filename):
        flash('Unsupported format. TalentLens AI currently parses .pdf and .docx documents.')
        return redirect(url_for('index'))

    try:
        resume_text = extract_text_from_file(uploaded_file)
    except Exception as e:
        flash(f'Unable to parse document text: {e}')
        return redirect(url_for('index'))

    if not resume_text or not resume_text.strip():
        flash('No readable text contents found in the uploaded resume.')
        return redirect(url_for('index'))

    # Execute classification and metrics analysis
    category = predict_category(resume_text)
    metrics = extract_resume_metrics(resume_text)

    result = {
        'filename': uploaded_file.filename,
        'category': category,
        'metrics': metrics,
    }

    # Perform semantic similarity calculation if Job Description provided
    if jd_text:
        try:
            score = match_score(resume_text, jd_text)
        except RuntimeError:
            app.logger.exception('Semantic resume matching failed.')
            flash('Unable to load the semantic matching model. Check your internet connection and try again.')
            return redirect(url_for('index'))
        verdict, level = score_verdict(score)
        result['score'] = score
        result['verdict'] = verdict
        result['level'] = level

    # Generate deep candidate analysis via TalentLens AI engine
    analysis = analyze_resume(resume_text, category, jd_text if jd_text else None)
    result['analysis'] = analysis

    return render_template('result.html', result=result)


if __name__ == '__main__':
    app.run(debug=True)
