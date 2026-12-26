@echo off
setlocal
set "HERE=%~dp0"
set "REPO=%HERE%..\.."
if exist "%REPO%\.venv-s1\Scripts\python.exe" (
  "%REPO%\.venv-s1\Scripts\python.exe" "%HERE%s1_menu.py"
  goto :done
)
if exist "%REPO%\.venv-sim\Scripts\python.exe" (
  "%REPO%\.venv-sim\Scripts\python.exe" "%HERE%s1_menu.py"
  goto :done
)
echo [menu] Python venv not found. Check project folder.
pause
:done
endlocal