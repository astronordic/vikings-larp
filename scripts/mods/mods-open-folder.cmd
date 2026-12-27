@echo off
rem Opens the mods folder beside vikings-larp.exe, creating it if needed.
rem Keep this file beside vikings-larp.exe.
rem vikings-larp never writes into the game folder, so look for the game here and above.
for %%I in ("%~dp0.") do set "dir=%%~fI"
:up
if exist "%dir%\game_scarlett_master.exe" goto game
for %%I in ("%dir%\..") do set "parent=%%~fI"
if /i "%parent%"=="%dir%" goto open
set "dir=%parent%"
goto up
:game
echo This is inside the game folder. vikings-larp never writes there.
pause
exit /b 1
:open
if not exist "%~dp0mods\" mkdir "%~dp0mods"
explorer "%~dp0mods"
