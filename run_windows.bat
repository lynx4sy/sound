@echo off
chcp 65001 >nul
echo جاري تثبيت المكتبات وتشغيل Intercom 10...
python -m pip install --upgrade pip >nul
python -m pip install -r requirements.txt
python intercom_desktop.py
pause
