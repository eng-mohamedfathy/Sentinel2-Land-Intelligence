$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    Write-Error "Existing .venv was not found. Extract the website folder into the project root." -ErrorAction Continue
    exit 1
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -c "import streamlit, plotly, torch, torchvision, pandas, numpy, PIL, rasterio; from importlib.metadata import version; from packaging.version import Version; assert Version(version('streamlit')) >= Version('1.67')"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Check the project dependencies. From the project root run: .\.venv\Scripts\python.exe -m pip install -r website\requirements.txt" -ErrorAction Continue
        exit 1
    }
    & $Python -m streamlit run app.py
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
