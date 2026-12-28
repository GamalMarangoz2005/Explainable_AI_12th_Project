# Explainable and Responsible Credit-Risk Decision Support System

## Overview
Leakage-safe credit-risk scoring system built on the UCI Statlog German Credit Data.
The system separates an untouched 20% stratified test set before any learned preprocessing,
compares Logistic Regression against LightGBM (or Random Forest fallback), freezes the
decision threshold using development cross-validation, provides global/local/counterfactual
explanations, audits group fairness and mitigation, simulates PSI/KS drift, and serves
predictions via Streamlit from a single saved pipeline.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt