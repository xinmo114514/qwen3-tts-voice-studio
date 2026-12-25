@echo off
rem Copyright (c) 2026 xinmo114514
rem SPDX-License-Identifier: 0BSD
chcp 65001 >nul
cd /d "%~dp0"
python start_webui.py %*
pause
