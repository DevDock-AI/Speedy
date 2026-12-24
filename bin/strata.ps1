# The earlier name of speedy.ps1: runs it.
& (Join-Path $PSScriptRoot 'speedy.ps1') @args
exit $LASTEXITCODE
