@echo off
cd /d "%~dp0"

if not exist ".git" (
    git init -b main
    git remote add origin https://github.com/jsbae7788/OCRmeas.git
)

git add .

set /p msg=Commit message (Enter for update): 
if "%msg%"=="" set msg=update

git commit -m "%msg%"
git branch -M main
git push -u origin main

pause
