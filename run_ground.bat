@echo off
REM Ground mode: drive a scout rover with the keyboard while YOLO detects camouflaged targets on its camera.
REM Usage: run_ground.bat [yolo^|baseline] [seed]
set MODE=%1
if "%MODE%"=="" set MODE=yolo
set SEED=%2
if "%SEED%"=="" set SEED=42
start "Ground scout controls" wsl -d Ubuntu-24.04 -- bash /mnt/c/ES-proj/Desert-proj/scripts/ground_teleop.sh
wsl -d Ubuntu-24.04 -- bash /mnt/c/ES-proj/Desert-proj/scripts/run_ground.sh %MODE% %SEED%
