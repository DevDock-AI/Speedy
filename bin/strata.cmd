@echo off
rem The earlier name of speedy.cmd: runs it.
call "%~dp0speedy.cmd" %*
exit /b %ERRORLEVEL%
