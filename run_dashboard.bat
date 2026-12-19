@echo off
setlocal
cd /d "%~dp0"
title MemScope

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython

if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 goto fail
)

echo Installing / checking dependencies ^(first run takes a few minutes^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

rem Skip Streamlit's first-run email prompt
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" 2>nul
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

echo.
echo Starting MemScope - your browser will open at http://localhost:8501
echo Press Ctrl+C in this window to stop.
".venv\Scripts\python.exe" -m streamlit run streamlit_app.py
goto end

:nopython
echo Python was not found. Install Python 3.10 - 3.13 from python.org and tick "Add python.exe to PATH".
goto end

:fail
echo.
echo Something went wrong while setting up. Read the messages above.
echo If package installation failed, delete the .venv folder and try Python 3.12.

:end
pause
