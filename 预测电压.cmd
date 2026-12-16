@echo off
setlocal
python -X utf8 "%~dp0voltage.py" --show %*
set "result=%errorlevel%"
pause
exit /b %result%
