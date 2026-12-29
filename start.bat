@echo off
cd /d "%~dp0"
call conda activate motionlab
python -m streamlit run app.py --server.address 127.0.0.1
pause
