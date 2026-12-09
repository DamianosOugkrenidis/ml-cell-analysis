@echo off
REM ============================================================================
REM  RUN.BAT - ML Analysis System - Kentro Ekpompis Thessalonikis
REM  Trexei to ergo automata se kathe ypologisti me Windows + Python.
REM  Xrisi:  run.bat            -> xrisimopoiei data\measurements.csv
REM          run.bat <arxeio>   -> xrisimopoiei to diko sou dataset (csv/parquet)
REM          run.bat --test     -> ektelese mono ta unit tests
REM ============================================================================
setlocal EnableDelayedExpansion
chcp 65001 >nul

REM --- Paide sto fakelo tou script (doulevei apo opoudipote) -----------------
cd /d "%~dp0"

echo ============================================================
echo   ML ANALYSIS SYSTEM - Thessaloniki Cell Analysis
echo ============================================================
echo.

REM --- 1) Evresi Python -------------------------------------------------------
set "PY="
where py >nul 2>nul && (set "PY=py -3")
if not defined PY (
    where python >nul 2>nul && (set "PY=python")
)
if not defined PY (
    echo [ERROR] Den vrethike Python.
    echo Egkatestise Python 3.9+ apo https://www.python.org/downloads/
    echo Kai vevaiosou oti einai sto PATH.
    echo.
    pause
    exit /b 1
)
echo [OK] Python: !PY!

REM --- 2) Elegxos / egkatastasi vivliothikon ---------------------------------
!PY! -c "import numpy, pandas, sklearn, matplotlib" >nul 2>nul
if errorlevel 1 (
    echo [..] Leupei kapoia vivliothiki. Egkatastasi apo requirements...
    !PY! -m pip install --quiet --upgrade pip
    !PY! -m pip install --quiet numpy pandas scikit-learn matplotlib
    if errorlevel 1 (
        echo [ERROR] Apotyxan ta pip install. Elegxe to internet / pip.
        echo.
        pause
        exit /b 1
    )
)
echo [OK] Vivliothikes: numpy, pandas, scikit-learn, matplotlib
echo.

REM --- 2b) Unit tests (proairetiko) ------------------------------------------
if /i "%~1"=="--test" (
    echo [..] Ektelesi unit tests...
    !PY! ml_analysis.py --test
    set "TRC=!ERRORLEVEL!"
    echo.
    if "!TRC!"=="0" ( echo [OK] Ola ta tests perasan. ) else ( echo [ERROR] Apotyxan ta tests. )
    pause
    endlocal
    exit /b !TRC!
)

REM --- 3) Evresi dataset ------------------------------------------------------
set "DATA=%~1"
if "%DATA%"=="" (
    if exist "data\measurements.csv" (
        set "DATA=data\measurements.csv"
    ) else if exist "data\measurements_sample.csv" (
        set "DATA=data\measurements_sample.csv"
    ) else if exist "data\measurements.parquet" (
        set "DATA=data\measurements.parquet"
    )
)

if "%DATA%"=="" (
    echo [ERROR] Den vrethike dataset.
    echo Topothetise to arxeio sto: data\measurements.csv
    echo 'H trexe:  run.bat "C:\path\to\dataset.csv"
    echo.
    pause
    exit /b 1
)
if not exist "%DATA%" (
    echo [ERROR] To dataset den yparxei: %DATA%
    echo.
    pause
    exit /b 1
)
echo [OK] Dataset: %DATA%
echo.
echo [..] Ekkinisi analysis...
echo ------------------------------------------------------------

REM --- 4) Ektelesi ------------------------------------------------------------
!PY! ml_analysis.py --data "%DATA%" --train-subsample 120000
set "RC=%ERRORLEVEL%"

echo ------------------------------------------------------------
if "%RC%"=="0" (
    echo [OK] Oloklirothike epityxos.
) else (
    echo [ERROR] To programma termatistike me kwdiko %RC%.
)
echo.
pause
endlocal
exit /b %RC%