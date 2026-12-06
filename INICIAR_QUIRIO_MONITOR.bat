@echo off
cd /d "%~dp0"
echo =============================================
echo          QUIRIO MONITOR - INICIO
echo =============================================
where python >nul 2>nul
if errorlevel 1 (
  echo No se encontro Python. Instala Python 3.10 o superior.
  pause
  exit /b 1
)
if not exist .venv (
  echo Creando entorno virtual...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Instalando o verificando dependencias...
python -m pip install --upgrade pip
pip install -r requirements.txt
echo Abriendo Quirio Monitor en el navegador...
python -m streamlit run app.py
pause
