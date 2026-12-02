@echo off
setlocal
"%~dp0..\lidar_m20\.verify-venv\Scripts\pythonw.exe" "%~dp0scripts\tools\m20_workbench.py" --bundle "%~dp0sim2sim_artifacts\model_v11_platform_15000"
endlocal
