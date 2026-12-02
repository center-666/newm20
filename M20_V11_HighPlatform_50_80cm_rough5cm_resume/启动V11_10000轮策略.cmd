@echo off
setlocal
"%~dp0..\teacher_single_policy\.verify-venv\Scripts\pythonw.exe" "%~dp0scripts\tools\m20_workbench.py" --bundle "%~dp0sim2sim_artifacts\model_v11_10000_candidate"
endlocal
