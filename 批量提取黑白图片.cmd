@echo off
setlocal
python -X utf8 "%~dp0extract_features.py" %*
set "result=%errorlevel%"
pause
exit /b %result%
