@echo off
setlocal
set "WEBSITE_DIR=%~dp0"
set "PYTHON_EXE=%WEBSITE_DIR%..\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo Existing .venv was not found. Extract the website folder into the project root.
    exit /b 1
)
pushd "%WEBSITE_DIR%" || exit /b 1
"%PYTHON_EXE%" -c "import streamlit, plotly, torch, torchvision, pandas, numpy, PIL, rasterio; from importlib.metadata import version; from packaging.version import Version; assert Version(version('streamlit')) >= Version('1.67')"
if errorlevel 1 (
    echo The project environment is missing a dependency or needs the required Streamlit version.
    echo From the project root run: .venv\Scripts\python.exe -m pip install -r website\requirements.txt
    popd
    exit /b 1
)
"%PYTHON_EXE%" -m streamlit run app.py
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
