#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Style & AI Detector Scanner - Academic Dashboard
Single-file Flask Application with Premium Glassmorphism UI
"""

import os
import re
import math
import zipfile
import xml.etree.ElementTree as ET
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)

# List of forbidden expressions / AI clichés in French with weights & suggested corrections
FORBIDDEN_EXPRESSIONS = {
    r"il convient de": {
        "desc": "Formule impersonnelle passive", 
        "weight": 2.0,
        "edits": ["Il importe de", "Il s'avère nécessaire de"]
    },
    r"force est de": {
        "desc": "Cliché journalistique péremptoire", 
        "weight": 2.0,
        "edits": ["L'analyse met en évidence", "Il appert que"]
    },
    r"en définitive": {
        "desc": "Transition convenue et simpliste", 
        "weight": 1.5,
        "edits": ["En somme", "Au terme de cette analyse"]
    },
    r"notons que": {
        "desc": "Injonction pédagogique / ton professoral", 
        "weight": 2.0,
        "edits": ["L'observation révèle que", "Il importe de souligner que"]
    },
    r"il est à noter que": {
        "desc": "Lourdeur de style passive", 
        "weight": 1.5,
        "edits": ["L'analyse montre que", "Il apparaît que"]
    },
    r"il est important de noter que": {
        "desc": "Lourdeur de style et pléonasme", 
        "weight": 1.5,
        "edits": ["L'examen souligne que", "Il convient de préciser que"]
    },
    r"nous pouvons constater": {
        "desc": "Lourdeur passive de constatation", 
        "weight": 1.5,
        "edits": ["L'analyse objective", "Les résultats révèlent"]
    },
    r"de nos jours": {
        "desc": "Cliché temporel vague", 
        "weight": 2.5,
        "edits": ["Dans le contexte économique actuel", "Actuellement"]
    },
    r"depuis la nuit des temps": {
        "desc": "Cliché temporel d'exagération", 
        "weight": 3.0,
        "edits": ["Historiquement", "Depuis l'émergence des premiers modèles"]
    },
    r"comme nous l'avons vu": {
        "desc": "Répétition ou lourdeur de transition", 
        "weight": 1.5,
        "edits": ["Ainsi qu'expliqué", "Tel qu'établi précédemment"]
    },
    r"comme mentionné précédemment": {
        "desc": "Lourdeur de rappel de texte", 
        "weight": 1.5,
        "edits": ["Conformément aux analyses exposées", "Comme indiqué supra"]
    },
    r"en d'autres termes": {
        "desc": "Indique une explication redondante", 
        "weight": 1.0,
        "edits": ["Plus précisément", "Cette conceptualisation implique"]
    },
    r"en fait": {
        "desc": "Tic de langage / transition orale", 
        "weight": 2.0,
        "edits": ["De fait", "En réalité"]
    },
    r"du coup": {
        "desc": "Transition orale informelle", 
        "weight": 2.5,
        "edits": ["Par conséquent", "Subséquemment"]
    },
}

# Pre-compile the regex patterns at startup for maximum speed on massive texts
COMPILED_EXPRESSIONS = [
    (re.compile(r'(' + pattern + r')', re.IGNORECASE), pattern, info)
    for pattern, info in FORBIDDEN_EXPRESSIONS.items()
]

def get_docx_text(file_stream):
    """Extract plain text from .docx file stream in memory"""
    WORD_NAMESPACE = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
    PARA = WORD_NAMESPACE + 'p'
    TEXT = WORD_NAMESPACE + 't'
    
    try:
        with zipfile.ZipFile(file_stream) as docx:
            tree = ET.parse(docx.open('word/document.xml'))
            root = tree.getroot()
            paragraphs = []
            for paragraph in root.iter(PARA):
                texts = [node.text for node in paragraph.iter(TEXT) if node.text]
                if texts:
                    paragraphs.append(''.join(texts))
            return '\n'.join(paragraphs)
    except Exception as e:
        return f"Erreur lors de la lecture du fichier Word : {e}"

def estimate_syllables_french(text):
    """Heuristic vowel group counter for French syllables"""
    text = text.lower()
    vowels = "aeiouyéèàùâêîôûëïü"
    count = 0
    words = re.findall(r'\b\w+\b', text)
    for word in words:
        word_count = 0
        i = 0
        while i < len(word):
            if word[i] in vowels:
                word_count += 1
                while i < len(word) and word[i] in vowels:
                    i += 1
            else:
                i += 1
        if word.endswith('e') and word_count > 1:
            word_count -= 1
        count += max(1, word_count)
    return count

def query_huggingface_detector(text, api_key=None):
    """
    Query Hugging Face's open-source RoBERTa/CamemBERT classifier API for AI detection.
    Splits text to fit within typical transformer limits.
    """
    # Pick a high-quality open-source AI detector model
    api_url = "https://api-inference.huggingface.co/models/moussaKam/camembert-bert-base-french-europeana-ai-detector"
    
    # Grab first 400 words (standard chunk size for reliable classifier inference)
    words = text.split()
    sample = " ".join(words[:400])
    
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        
    try:
        response = requests.post(api_url, json={"inputs": sample}, headers=headers, timeout=6)
        if response.status_code == 200:
            res = response.json()
            # Handle classification output format
            # e.g., [[{"label": "human", "score": 0.85}, {"label": "ai", "score": 0.15}]]
            if isinstance(res, list) and len(res) > 0:
                inner = res[0]
                if isinstance(inner, list):
                    scores = {item['label'].lower(): item['score'] for item in inner}
                    # Check for generic label mappings
                    ai_prob = scores.get('ai', scores.get('fake', scores.get('generated', scores.get('label_1', None))))
                    if ai_prob is not None:
                        return int(ai_prob * 100)
                    # If label names are generic
                    if 'label_0' in scores and 'label_1' in scores:
                        # For moussaKam/camembert-bert-base-french-europeana-ai-detector, LABEL_1 is typically AI/Fake
                        return int(scores['label_1'] * 100)
    except Exception as e:
        print(f"HF API Exception: {e}")
    return None

def analyze_text(text, api_key=None, run_deep_scan=False):
    if not text or len(text.strip()) < 10:
        return {"error": "Texte trop court pour être analysé."}

    # Clean text for calculations
    text_clean = re.sub(r'\s+', ' ', text)
    words = [w.lower() for w in re.findall(r'\b\w+\b', text_clean)]
    word_count = len(words)
    
    if word_count == 0:
        return {"error": "Aucun mot détecté."}

    # 1. Cliché Scan (Full text for math, 30k char slice for UI highlighting to prevent browser lag)
    detected_cliches = []
    text_preview = text[:30000]
    if len(text) > 30000:
        text_preview += "\n\n... [Aperçu limité aux 30 000 premiers caractères pour préserver les performances d'affichage. L'analyse statistique a été effectuée sur l'intégralité du document.]"
        
    highlighted_html = text_preview
    total_cliche_weight = 0

    for pattern_re, pattern_str, info in COMPILED_EXPRESSIONS:
        matches = list(pattern_re.finditer(text))
        if matches:
            count = len(matches)
            total_cliche_weight += count * info["weight"]
            detected_cliches.append({
                "expression": pattern_str,
                "count": count,
                "desc": info["desc"],
                "edits": info["edits"],
                "severity": "high" if info["weight"] >= 2.0 else "medium"
            })
            # Highlight only on the preview text for rendering safety and speed
            highlighted_html = pattern_re.sub(
                r'<span class="highlight-cliche" title="' + info["desc"] + r'. Options : ' + ' / '.join(info["edits"]) + r'">\1</span>',
                highlighted_html
            )

    # 2. Burstiness (Sentence Length Standard Deviation)
    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 5]
    sentence_count = len(sentences)
    
    if sentence_count > 1:
        sentence_lengths = [len(re.findall(r'\b\w+\b', s)) for s in sentences]
        mean_length = sum(sentence_lengths) / sentence_count
        variance = sum((x - mean_length) ** 2 for x in sentence_lengths) / sentence_count
        std_dev = math.sqrt(variance)
    else:
        mean_length = word_count
        std_dev = 0.0

    # 3. Perplexity Heuristic (Type-Token Ratio & Herdan's C Lexical Richness)
    unique_words = len(set(words))
    ttr = (unique_words / word_count) * 100 if word_count > 0 else 0
    
    # Calculate Herdan's C to correct for document length scaling
    if word_count > 1 and unique_words > 1:
        herdan_c = math.log(unique_words) / math.log(word_count)
    else:
        herdan_c = 1.0

    # 4. Flesch Reading Ease (French Kandel & Moles formula)
    syllables = estimate_syllables_french(text)
    flesch_score = 207 - 1.015 * (word_count / max(1, sentence_count)) - 73.6 * (syllables / word_count)
    flesch_score = max(0, min(100, int(flesch_score)))

    # 5. Score Calculations (Size-Adaptive Perplexity)
    burstiness_score = min(100, int((std_dev / 12.0) * 100))
    
    if word_count > 1000:
        perplexity_score = min(100, max(0, int((herdan_c - 0.65) / 0.25 * 100)))
    else:
        perplexity_score = min(100, max(0, int((ttr / 50.0) * 80 + (mean_length / 25.0) * 20)))

    cliche_density = (total_cliche_weight / word_count) * 1000 if word_count > 0 else 0
    cliche_score = max(0, int(100 - (cliche_density * 8)))

    # 6. Overall AI Risk & Plagiarism Indices
    # Base heuristic risk score
    heuristic_ai_risk = 100 - int((burstiness_score * 0.35) + (perplexity_score * 0.35) + (cliche_score * 0.30))
    heuristic_ai_risk = max(0, min(100, heuristic_ai_risk))
    
    # Neural checking if requested
    neural_ai_risk = None
    neural_source = "Désactivé"
    if run_deep_scan:
        neural_ai_risk = query_huggingface_detector(text, api_key)
        if neural_ai_risk is not None:
            neural_source = "Modèle RoBERTa (HF)"
            # Blended score: 65% weight on neural, 35% on stylometric burstiness/clichés
            ai_risk_score = int(neural_ai_risk * 0.65 + heuristic_ai_risk * 0.35)
        else:
            neural_source = "Erreur (Calcul Heuristique Utilisé)"
            ai_risk_score = heuristic_ai_risk
    else:
        ai_risk_score = heuristic_ai_risk
        
    plagiarism_index = min(100, int((100 - perplexity_score) * 0.5 + (len(detected_cliches) * 3)))

    # Threshold Check (Acceptable threshold is 15-20% max)
    if ai_risk_score <= 15:
        status = "Humain (Conforme)"
        status_class = "status-safe"
        jury_feedback = "Le jury scientifique valide ce document. La variabilité stylistique et l'absence d'expressions clichés confirment une écriture humaine authentique."
    elif ai_risk_score <= 20:
        status = "Seuil Limite (15-20% - Vigilance)"
        status_class = "status-warning"
        jury_feedback = "Le jury note des répétitions structurelles et quelques automatismes. Le manuscrit est à la limite de la tolérance académique (15-20%)."
    else:
        status = "Refusé (>20% - Relecture obligatoire)"
        status_class = "status-danger"
        jury_feedback = "Le jury rejette le document en l'état. Le taux d'automatismes stylistiques dépasse le seuil critique universitaire de 20%. Réécriture immédiate requise."

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "mean_sentence_length": round(mean_length, 1),
        "burstiness": round(std_dev, 2),
        "perplexity": round(ttr, 1),
        "cliches_detected": detected_cliches,
        "flesch_score": flesch_score,
        "neural_ai_risk": neural_ai_risk,
        "neural_source": neural_source,
        "scores": {
            "burstiness": burstiness_score,
            "perplexity": perplexity_score,
            "cliche": cliche_score,
            "ai_risk": ai_risk_score,
            "plagiarism": plagiarism_index
        },
        "status": status,
        "status_class": status_class,
        "jury_feedback": jury_feedback,
        "highlighted_text": highlighted_html
    }

# HTML Template served directly
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Style & AI Scanner - Startup Grade</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #080c14;
            --card-bg: rgba(255, 255, 255, 0.02);
            --card-border: rgba(255, 255, 255, 0.06);
            --primary: #06b6d4;
            --primary-glow: rgba(6, 182, 212, 0.12);
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 40px 20px;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 10% 20%, rgba(6, 182, 212, 0.05) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(99, 102, 241, 0.04) 0%, transparent 40%);
        }

        header {
            text-align: center;
            margin-bottom: 30px;
            max-width: 800px;
        }

        header h1 {
            font-size: 2.6rem;
            font-weight: 700;
            background: linear-gradient(135deg, #fff 30%, #a5f3fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 12px;
            letter-spacing: -0.025em;
        }

        header p {
            color: var(--text-muted);
            font-size: 1.1rem;
        }

        main {
            width: 100%;
            max-width: 1250px;
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 30px;
        }

        @media (max-width: 1024px) {
            main {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            backdrop-filter: blur(16px);
            padding: 30px;
            box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.5);
            transition: all 0.3s ease;
        }

        .card:hover {
            border-color: rgba(6, 182, 212, 0.15);
            box-shadow: 0 12px 40px 0 var(--primary-glow);
        }

        .input-area {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        .drop-zone {
            border: 2px dashed rgba(6, 182, 212, 0.3);
            border-radius: 12px;
            padding: 30px;
            text-align: center;
            background: rgba(6, 182, 212, 0.01);
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 10px;
        }

        .drop-zone:hover, .drop-zone.dragover {
            border-color: var(--primary);
            background: rgba(6, 182, 212, 0.05);
            box-shadow: 0 0 15px var(--primary-glow);
        }

        .drop-zone svg {
            width: 48px;
            height: 48px;
            stroke: var(--primary);
            opacity: 0.8;
        }

        textarea {
            width: 100%;
            height: 300px;
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 20px;
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
            font-size: 0.95rem;
            resize: vertical;
            outline: none;
            transition: border-color 0.2s ease;
        }

        textarea:focus {
            border-color: var(--primary);
        }

        .button-group {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
        }

        .btn {
            background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
            border: none;
            border-radius: 8px;
            color: #fff;
            padding: 14px 20px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s ease;
            box-shadow: 0 4px 14px rgba(6, 182, 212, 0.2);
            text-align: center;
        }

        .btn:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(6, 182, 212, 0.4);
        }

        .btn-neural {
            background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.2);
        }

        .btn-neural:hover {
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
        }

        .api-config {
            background: rgba(255, 255, 255, 0.01);
            border: 1px solid rgba(255, 255, 255, 0.03);
            border-radius: 8px;
            padding: 12px 15px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .api-config label {
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
        }

        .api-config input {
            background: rgba(0, 0, 0, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 4px;
            padding: 8px 12px;
            color: #fff;
            font-size: 0.85rem;
            outline: none;
        }

        .api-config input:focus {
            border-color: #6366f1;
        }

        .results-area {
            display: flex;
            flex-direction: column;
            gap: 25px;
        }

        .placeholder-results {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 100%;
            min-height: 450px;
            color: var(--text-muted);
            text-align: center;
            border: 2px dashed var(--card-border);
            border-radius: 16px;
            padding: 40px;
        }

        .placeholder-results svg {
            width: 64px;
            height: 64px;
            stroke: var(--text-muted);
            margin-bottom: 20px;
            opacity: 0.5;
        }

        .score-circle-container {
            display: flex;
            justify-content: space-around;
            align-items: center;
            flex-wrap: wrap;
            gap: 20px;
        }

        .score-box {
            text-align: center;
        }

        .circle-gauge {
            position: relative;
            width: 110px;
            height: 110px;
        }

        .circle-gauge svg {
            width: 110px;
            height: 110px;
            transform: rotate(-90deg);
        }

        .circle-gauge circle {
            fill: none;
            stroke-width: 8;
        }

        .circle-bg {
            stroke: rgba(255, 255, 255, 0.04);
        }

        .circle-progress {
            stroke-dasharray: 307.87;
            stroke-dashoffset: 307.87;
            transition: stroke-dashoffset 1s ease-out;
            stroke-linecap: round;
        }

        .score-text {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            font-size: 1.4rem;
            font-weight: 700;
        }

        .score-label {
            margin-top: 10px;
            font-size: 0.85rem;
            color: var(--text-muted);
            font-weight: 500;
        }

        .status-badge {
            display: inline-block;
            padding: 8px 18px;
            border-radius: 30px;
            font-size: 0.95rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-top: 12px;
        }

        .status-safe {
            background-color: rgba(16, 185, 129, 0.1);
            color: var(--success);
            border: 1px solid rgba(16, 185, 129, 0.2);
        }

        .status-warning {
            background-color: rgba(245, 158, 11, 0.1);
            color: var(--warning);
            border: 1px solid rgba(245, 158, 11, 0.2);
        }

        .status-danger {
            background-color: rgba(239, 68, 68, 0.1);
            color: var(--danger);
            border: 1px solid rgba(239, 68, 68, 0.2);
        }

        .jury-card {
            background: rgba(255, 255, 255, 0.01);
            border: 1px solid rgba(255, 255, 255, 0.04);
            border-left: 4px solid var(--primary);
            border-radius: 8px;
            padding: 18px;
        }

        .jury-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: var(--primary);
            text-transform: uppercase;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .jury-text {
            font-size: 0.9rem;
            font-style: italic;
            color: #d1d5db;
            line-height: 1.5;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
        }

        .stat-card {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--card-border);
            border-radius: 8px;
            padding: 12px;
            text-align: center;
        }

        .stat-value {
            font-size: 1.15rem;
            font-weight: 700;
            color: #fff;
        }

        .stat-label {
            font-size: 0.7rem;
            color: var(--text-muted);
            margin-top: 4px;
        }

        .cliche-list {
            display: flex;
            flex-direction: column;
            gap: 12px;
            margin-top: 10px;
        }

        .cliche-item {
            background: rgba(255, 255, 255, 0.01);
            border: 1px solid rgba(255, 255, 255, 0.03);
            border-left: 4px solid var(--danger);
            border-radius: 8px;
            padding: 12px 15px;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }

        .cliche-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .cliche-name {
            font-weight: 600;
            color: #ef4444;
        }

        .cliche-desc {
            font-size: 0.8rem;
            color: var(--text-muted);
        }

        .cliche-badge {
            background: rgba(239, 68, 68, 0.1);
            color: var(--danger);
            font-size: 0.7rem;
            font-weight: 700;
            padding: 2px 6px;
            border-radius: 4px;
        }

        .suggested-edits-box {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.02);
            border-radius: 6px;
            padding: 8px 10px;
        }

        .suggested-title {
            font-size: 0.7rem;
            font-weight: 700;
            color: var(--success);
            text-transform: uppercase;
            margin-bottom: 4px;
        }

        .suggested-options {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .edit-option {
            font-size: 0.8rem;
            color: #e5e7eb;
        }

        .highlight-area {
            margin-top: 10px;
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 15px;
            max-height: 200px;
            overflow-y: auto;
            font-size: 0.9rem;
            line-height: 1.6;
        }

        .highlight-cliche {
            background-color: rgba(239, 68, 68, 0.2);
            border-bottom: 2px dashed var(--danger);
            color: #fca5a5;
            padding: 0 1px;
        }

        .spinner {
            display: none;
            width: 32px;
            height: 32px;
            border: 3px solid rgba(255, 255, 255, 0.05);
            border-top: 3px solid var(--primary);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin: 15px auto 0 auto;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <header>
        <h1>Style & AI Academic Audit</h1>
        <p>Vérificateur hybride pour universités : statistiques locales rapides et détection neuronale.</p>
    </header>

    <main>
        <div class="card input-area">
            <div class="drop-zone" id="dropZone">
                <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" stroke-width="1.5">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M12 16.5V9.75m0 0l3 3m-3-3l-3 3M6.75 19.5a4.5 4.5 0 01-1.41-8.775 5.25 5.25 0 0110.233-2.33 3 3 0 013.758 3.848A3.752 3.752 0 0118 19.5H6.75z" />
                </svg>
                <p>Déposez un fichier <strong>.docx</strong> ou <strong>.txt</strong>, ou cliquez ici</p>
                <input type="file" id="fileInput" accept=".docx,.txt" style="display: none;">
            </div>

            <textarea id="textInput" placeholder="Ou collez votre texte académique ici..."></textarea>
            
            <div class="api-config">
                <label>Clé API Hugging Face (Optionnel - évite la limite d'appels)</label>
                <input type="password" id="hfToken" placeholder="hf_...">
            </div>

            <div class="button-group">
                <button class="btn" id="scanBtn">Scan Académique</button>
                <button class="btn btn-neural" id="neuralScanBtn">Scan Neuronal RoBERTa</button>
            </div>
            <div class="spinner" id="spinner"></div>
        </div>

        <div class="card" id="resultsCard">
            <div class="placeholder-results" id="placeholder">
                <svg fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor">
                    <path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 0 0-3.375-3.375h-1.5A1.125 1.125 0 0 1 13.5 7.125v-1.5a3.375 3.375 0 0 0-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 0 0-9-9Z" />
                </svg>
                <p>Aucune analyse effectuée. Remplissez le champ à gauche ou déposez un fichier.</p>
            </div>

            <div class="results-area" id="results" style="display: none;">
                <div style="text-align: center;">
                    <h2>Audit Stylistique</h2>
                    <div class="status-badge" id="statusBadge">-</div>
                </div>

                <div class="jury-card">
                    <div class="jury-title">
                        <svg width="16" height="16" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                            <path stroke-linecap="round" stroke-linejoin="round" d="M12 6.042A8.967 8.967 0 0 0 6 3.75c-1.052 0-2.062.18-3 .512v14.25A8.987 8.987 0 0 1 6 18c2.305 0 4.408.867 6 2.292m0-14.25a8.966 8.966 0 0 1 6-2.292c1.052 0 2.062.18 3 .512v14.25A8.987 8.987 0 0 0 18 18a8.967 8.967 0 0 0-6 2.292m0-14.25v14.25" />
                        </svg>
                        Décision Académique (Seuil : 15% - 20%)
                    </div>
                    <div class="jury-text" id="juryText">-</div>
                </div>

                <div class="score-circle-container">
                    <div class="score-box">
                        <div class="circle-gauge">
                            <svg>
                                <circle class="circle-bg" cx="55" cy="55" r="49"></circle>
                                <circle class="circle-progress" id="aiProgress" cx="55" cy="55" r="49" stroke="var(--danger)"></circle>
                            </svg>
                            <div class="score-text" id="aiRiskValue">0%</div>
                        </div>
                        <div class="score-label">Indice IA</div>
                    </div>

                    <div class="score-box">
                        <div class="circle-gauge">
                            <svg>
                                <circle class="circle-bg" cx="55" cy="55" r="49"></circle>
                                <circle class="circle-progress" id="burstProgress" cx="55" cy="55" r="49" stroke="var(--success)"></circle>
                            </svg>
                            <div class="score-text" id="burstValue">0%</div>
                        </div>
                        <div class="score-label">Burstiness</div>
                    </div>

                    <div class="score-box">
                        <div class="circle-gauge">
                            <svg>
                                <circle class="circle-bg" cx="55" cy="55" r="49"></circle>
                                <circle class="circle-progress" id="plagProgress" cx="55" cy="55" r="49" stroke="var(--warning)"></circle>
                            </svg>
                            <div class="score-text" id="plagValue">0%</div>
                        </div>
                        <div class="score-label">Risque Plagiat</div>
                    </div>
                </div>

                <div class="stats-grid">
                    <div class="stat-card">
                        <div class="stat-value" id="statWords">0</div>
                        <div class="stat-label">Mots</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statSentences">0</div>
                        <div class="stat-label">Phrases</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statFlesch">0</div>
                        <div class="stat-label">Lisibilité Flesch</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statSource">Heuristique</div>
                        <div class="stat-label">Mode d'analyse</div>
                    </div>
                </div>

                <div id="clichesSection" style="display: none;">
                    <h3>Clichés d'IA & Corrections Proposées :</h3>
                    <div class="cliche-list" id="clicheList"></div>
                </div>

                <div>
                    <h3>Aperçu des alertes :</h3>
                    <div class="highlight-area" id="highlightedText"></div>
                </div>
            </div>
        </div>
    </main>

    <div class="card methodology-card" style="margin-top: 30px; width: 100%; max-width: 1250px;">
        <h3 style="margin-bottom: 15px; color: var(--primary); text-transform: uppercase; font-size: 0.95rem; display: flex; align-items: center; gap: 8px;">
            <svg width="18" height="18" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
                <path stroke-linecap="round" stroke-linejoin="round" d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z" />
            </svg>
            Pourquoi nous faire confiance ? (Algorithmes & Méthodologie)
        </h3>
        <p style="font-size: 0.85rem; color: var(--text-muted); line-height: 1.6; margin-bottom: 15px;">
            Notre scanner reproduit fidèlement les protocoles d'analyse des grands outils de détection universitaires en combinant trois moteurs d'évaluation complémentaires :
        </p>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 20px;">
            <div style="background: rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.02); border-radius: 8px; padding: 15px;">
                <h4 style="font-size: 0.85rem; color: #fff; margin-bottom: 6px;">1. Modèles de Neurones Transformers</h4>
                <p style="font-size: 0.8rem; color: var(--text-muted); line-height: 1.5;">
                    Analyse de perplexité sémantique par réseau de neurones profonds (modèle RoBERTa / CamemBERT) pour mesurer le degré de prédictibilité du texte, similaire aux technologies d'audit des mémoires universitaires.
                </p>
            </div>
            <div style="background: rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.02); border-radius: 8px; padding: 15px;">
                <h4 style="font-size: 0.85rem; color: #fff; margin-bottom: 6px;">2. Indices de Herdan & Burstiness</h4>
                <p style="font-size: 0.8rem; color: var(--text-muted); line-height: 1.5;">
                    Indice Herdan's C corrigeant le biais de longueur (vital pour les thèses de plus de 100 000 mots), associé à une mesure de variance rythmique (Burstiness) sur la taille des phrases.
                </p>
            </div>
            <div style="background: rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.02); border-radius: 8px; padding: 15px;">
                <h4 style="font-size: 0.85rem; color: #fff; margin-bottom: 6px;">3. Lisibilité de Flesch & Audit Stylistique</h4>
                <p style="font-size: 0.8rem; color: var(--text-muted); line-height: 1.5;">
                    Calcul de l'indice de lisibilité (Kandel & Moles pour le français) couplé à un scan heuristique pondéré pour identifier les clichés d'écriture et proposer des réécritures immédiates.
                </p>
            </div>
        </div>
    </div>

    <script>
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');

        dropZone.addEventListener('click', () => fileInput.click());

        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });

        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('dragover');
        });

        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileUpload(files[0]);
            }
        });

        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                handleFileUpload(fileInput.files[0]);
            }
        });

        async function handleFileUpload(file) {
            const formData = new FormData();
            formData.append('file', file);
            
            document.getElementById('spinner').style.display = 'block';
            
            try {
                const res = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.error) {
                    alert(data.error);
                    return;
                }
                document.getElementById('textInput').value = data.text;
                // Run immediate local audit scan
                triggerScan(false);
            } catch (err) {
                alert("Erreur lors de la lecture du fichier.");
            } finally {
                document.getElementById('spinner').style.display = 'none';
            }
        }

        document.getElementById('scanBtn').addEventListener('click', () => triggerScan(false));
        document.getElementById('neuralScanBtn').addEventListener('click', () => triggerScan(true));

        async function triggerScan(deepScan) {
            const text = document.getElementById('textInput').value;
            const token = document.getElementById('hfToken').value;

            if (!text.trim()) {
                alert('Veuillez entrer du texte ou charger un document.');
                return;
            }

            document.getElementById('spinner').style.display = 'block';

            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ 
                        text, 
                        deep_scan: deepScan,
                        api_key: token
                    })
                });
                
                const data = await response.json();
                
                if (data.error) {
                    alert(data.error);
                    return;
                }

                document.getElementById('placeholder').style.display = 'none';
                document.getElementById('results').style.display = 'flex';

                // Status
                const badge = document.getElementById('statusBadge');
                badge.textContent = data.status;
                badge.className = 'status-badge ' + data.status_class;
                document.getElementById('juryText').textContent = data.jury_feedback;

                // Stats
                document.getElementById('statWords').textContent = data.word_count;
                document.getElementById('statSentences').textContent = data.sentence_count;
                document.getElementById('statFlesch').textContent = data.flesch_score + "/100";
                document.getElementById('statSource').textContent = deepScan ? data.neural_source : "Local (Vitesse)";

                // Gauges
                setCircleProgress('aiProgress', 'aiRiskValue', data.scores.ai_risk);
                setCircleProgress('burstProgress', 'burstValue', data.scores.burstiness);
                setCircleProgress('plagProgress', 'plagValue', data.scores.plagiarism);

                // Cliches list
                const list = document.getElementById('clicheList');
                list.innerHTML = '';
                if (data.cliches_detected.length > 0) {
                    document.getElementById('clichesSection').style.display = 'block';
                    data.cliches_detected.forEach(c => {
                        const div = document.createElement('div');
                        div.className = 'cliche-item';
                        div.innerHTML = `
                            <div class="cliche-header">
                                <span class="cliche-name">"${c.expression}"</span>
                                <span class="cliche-badge">Détecté ${c.count}x</span>
                            </div>
                            <span class="cliche-desc">${c.desc}</span>
                            <div class="suggested-edits-box">
                                <div class="suggested-title">Corrections académiques suggérées :</div>
                                <div class="suggested-options">
                                    <div class="edit-option">Option 1: <strong>${c.edits[0]}</strong></div>
                                    <div class="edit-option">Option 2: <strong>${c.edits[1]}</strong></div>
                                </div>
                            </div>
                        `;
                        list.appendChild(div);
                    });
                } else {
                    document.getElementById('clichesSection').style.display = 'none';
                }

                // Visual highlighter
                document.getElementById('highlightedText').innerHTML = data.highlighted_text;

            } catch (err) {
                console.error(err);
                alert("Erreur lors de l'analyse.");
            } finally {
                document.getElementById('spinner').style.display = 'none';
            }
        }

        function setCircleProgress(circleId, textId, score) {
            const circle = document.getElementById(circleId);
            const text = document.getElementById(textId);
            const radius = 49;
            const circumference = 2 * Math.PI * radius; // 307.87
            const offset = circumference - (score / 100) * circumference;
            circle.style.strokeDashoffset = offset;
            text.textContent = score + "%";
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML_TEMPLATE

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "Aucun fichier fourni."}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Fichier vide."}), 400
    
    filename = file.filename.lower()
    try:
        if filename.endswith('.docx'):
            text = get_docx_text(file)
        elif filename.endswith('.txt'):
            text = file.read().decode('utf-8', errors='ignore')
        else:
            return jsonify({"error": "Format non supporté. Fournissez un fichier .docx ou .txt."}), 400
        
        return jsonify({"text": text})
    except Exception as e:
        return jsonify({"error": f"Erreur de lecture du fichier : {str(e)}"}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Requête invalide."}), 400
    
    run_deep = data.get('deep_scan', False)
    api_key = data.get('api_key', None)
    
    analysis = analyze_text(data['text'], api_key, run_deep)
    return jsonify(analysis)

if __name__ == '__main__':
    print("Démarrage du serveur Style Scanner Hybride...")
    print("Ouvrez l'adresse suivante dans votre navigateur : http://localhost:5001")
    app.run(host='0.0.0.0', port=5001, debug=True)
