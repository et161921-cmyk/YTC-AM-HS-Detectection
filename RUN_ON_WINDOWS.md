# Run on Windows

Open PowerShell and run:

```powershell
cd C:\xampp\htdocs\YTC-AM-HS-Detectection
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python tests\smoke_test.py
streamlit run app.py
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current terminal only, then activate again. Do not upload `.venv`, API keys, or private user identifiers to GitHub.
