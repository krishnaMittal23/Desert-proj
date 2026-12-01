@echo off
REM Camouflage detection demo. Usage: run_demo.bat [yolo^|baseline] [seed] [rviz]
REM RViz is off by default for speed; add "rviz" as the third argument to open it, e.g. run_demo.bat yolo 42 rviz
set MODE=%1
if "%MODE%"=="" set MODE=yolo
set SEED=%2
if "%SEED%"=="" set SEED=42
wsl -d Ubuntu-24.04 -- bash /mnt/c/ES-proj/Desert-proj/scripts/run_demo.sh %MODE% %SEED% %3
