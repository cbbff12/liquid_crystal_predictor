@echo off
setlocal
python -X utf8 "%~dp0batch_predict.py" --show
set "result=%errorlevel%"
pause
exit /b %result%
