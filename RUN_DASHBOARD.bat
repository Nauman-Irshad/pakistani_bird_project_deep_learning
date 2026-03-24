@echo off
cd /d "%~dp0"
echo Starting Streamlit dashboard...
echo Open http://localhost:8501 in your browser
streamlit run web/app.py
