@echo off
setlocal
cd /d "%~dp0"
set "PYW_EXE=C:\Users\BJS1\AppData\Local\Programs\Python\Python310\pythonw.exe"
if not exist "%PYW_EXE%" set "PYW_EXE=pythonw"
start "" "%PYW_EXE%" "%~dp0main.py" %*
endlocal
exit /b 0
