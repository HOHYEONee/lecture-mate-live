@echo off
setlocal
start "" /min powershell.exe -NoLogo -NoProfile -STA -ExecutionPolicy Bypass -WindowStyle Hidden -File "%~dp0scripts\launch-evaluation.ps1"
