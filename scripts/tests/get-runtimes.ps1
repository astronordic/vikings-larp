# Offline checks of get-runtimes.ps1. Run under Windows PowerShell 5.1 or pwsh; every call uses -WhatIf.
$ErrorActionPreference = 'Stop'
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('vikings-larp-runtimes-[test]-' + [guid]::NewGuid().ToString('N'))
$installer = Join-Path $fixture 'scripts/get-runtimes.ps1'

function Get-Plan([string]$Arguments) {
    # A process of its own, because -WhatIf messages go to the host.
    $shell = (Get-Process -Id $PID).Path
    $command = "& '$($installer -replace "'", "''")' -WhatIf $Arguments"
    $ErrorActionPreference = 'Continue'
    $output = & $shell -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command $command 2>&1 | Out-String -Width 4096
    if ($LASTEXITCODE -ne 0) { throw "Runtime preview failed with exit $LASTEXITCODE.`n$output" }
    $output
}

function Assert-Plan([string]$Output, [string[]]$Labels) {
    if ([regex]::Matches($Output, 'Download and verify ').Count -ne $Labels.Count) {
        throw "Unexpected number of components:`n$Output"
    }
    foreach ($label in $Labels) {
        if (-not $Output.Contains("Download and verify $label")) { throw "Missing $label in:`n$Output" }
    }
}

function Test-Verifier {
    # Dot-source in this scope to reach the real verifier.
    . $installer -Components SDL3 -WhatIf

    $file = Join-Path $fixture 'abc.dll'
    [IO.File]::WriteAllText($file, 'abc')
    $hash = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    if (Get-VerificationError $file $hash) { throw 'A matching SHA-256 was rejected.' }
    if (-not (Get-VerificationError $file ('0' * 64))) { throw 'SHA-256 mismatch was not reported.' }

    # Keep the publisher checks offline, including a misleading CN prefix.
    function Get-AuthenticodeSignature { $result }
    $result = @{ Status = 'Valid'; SignerCertificate = @{ Subject = 'CN=Example Corp, O=Example Corp' } }
    if (Get-VerificationError $file $hash 'Example Corp') { throw 'Valid publisher was rejected.' }
    if (-not (Get-VerificationError $file $hash 'Example')) { throw 'Partial publisher name was accepted.' }
    $result.Status = 'NotTrusted'
    if (-not (Get-VerificationError $file $hash 'Example Corp')) { throw 'Untrusted signature was accepted.' }
}

try {
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($installer))
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '../get-runtimes.ps1') -Destination $installer

    $plan = Get-Plan '-Components D3D12,SDL3'
    Assert-Plan $plan @('Microsoft Direct3D', 'SDL3')
    if (-not $plan.Contains((Join-Path $fixture 'D3D12'))) { throw "Wrong default destination:`n$plan" }

    $dest = Join-Path $fixture 'custom [dir]'
    $plan = Get-Plan "-Destination '$dest' -Components SDL3"
    if (-not $plan.Contains($dest) -or (Test-Path -LiteralPath $dest)) { throw "Wrong preview destination:`n$plan" }

    Assert-Plan (Get-Plan) @('Microsoft Direct3D', 'NVIDIA DLSS', 'NVIDIA Streamline',
        'Universal MFG', 'AMD FidelityFX', 'Intel XeSS', 'SDL3')

    $accepted = $true
    try { & $installer -Components nope -WhatIf } catch { $accepted = $false }
    if ($accepted) { throw 'An unknown component was accepted.' }

    Test-Verifier
    Write-Host 'Runtime download checks passed.'
} finally {
    if (Test-Path -LiteralPath $fixture) { Remove-Item -LiteralPath $fixture -Recurse -Force }
}
