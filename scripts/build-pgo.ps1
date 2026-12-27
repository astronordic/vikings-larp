#requires -Version 5.1
<#
.SYNOPSIS
Builds vikings-larp.exe with profile-guided optimization, in two steps.
.DESCRIPTION
1. -Step Instrument builds an executable that counts what it runs. Play or
   bench it with LARP_PGO_DUMP naming a file and LLVM_PROFILE_FILE naming the
   raw profile. Creating the LARP_PGO_DUMP file writes the profile.
2. -Step Optimize merges the raw profiles in -Profiles and builds with them.
Needs the matching profile tool: rustup component add llvm-tools
.EXAMPLE
powershell -File scripts\build-pgo.ps1 -Step Instrument -TargetDir D:\pgo
#>
param(
    [Parameter(Mandatory)][ValidateSet('Instrument', 'Optimize')][string]$Step,
    [Parameter(Mandatory)][string]$TargetDir,
    [string]$Profiles
)
$ErrorActionPreference = 'Stop'
$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
$triple = 'x86_64-pc-windows-msvc'
$flags = @('-C', 'target-cpu=x86-64-v3')
if ($Step -eq 'Instrument') {
    $flags += '-C', 'profile-generate', '--cfg', 'larp_pgo'
    $out = Join-Path $TargetDir 'instrument'
} else {
    if (-not $Profiles) { throw '-Profiles names the folder with the .profraw files.' }
    $raw = @(Get-ChildItem -LiteralPath $Profiles -Filter *.profraw)
    if (-not $raw) { throw "No .profraw file in '$Profiles'." }
    $merged = Join-Path $Profiles 'merged.profdata'
    Push-Location $repo
    try { $sysroot = (& rustc --print sysroot).Trim() } finally { Pop-Location }
    $tool = Join-Path $sysroot "lib\rustlib\$triple\bin\llvm-profdata.exe"
    & $tool merge -o $merged $raw.FullName
    if ($LASTEXITCODE -ne 0) { throw 'llvm-profdata failed.' }
    $flags += '-C', "profile-use=$merged"
    $out = Join-Path $TargetDir 'optimize'
}
$env:RUSTFLAGS = $null
$env:CARGO_ENCODED_RUSTFLAGS = $flags -join [string][char]0x1F
$env:CARGO_TARGET_DIR = $out
Push-Location $repo
try { & cargo build --release --locked -p larp --target $triple } finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw 'The build failed.' }
Write-Output (Join-Path $out "$triple\release\vikings-larp.exe")
