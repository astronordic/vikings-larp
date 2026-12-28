# Run with Windows PowerShell. No Cargo, DXC, NSIS or network required.
$ErrorActionPreference = 'Stop'
$temp = [IO.Path]::GetTempPath()
$fixture = Join-Path $temp ('vikings-larp-package-[local]-' + [guid]::NewGuid().ToString('N'))
$packager = Join-Path $fixture 'scripts\build-release.ps1'
$target = Join-Path $fixture 'target'

function Set-FixtureFile([string]$Name, [string]$Content) {
    $path = Join-Path $fixture $Name
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path))
    [IO.File]::WriteAllText($path, $Content)
}

# No commits needed. Leave status to Git so the test exercises its real porcelain output.
function git {
    if ($args[2] -eq 'rev-parse') { return 'a' * 40 }
    & git.exe @args
}

function Assert-PackageFailure([string]$Pattern) {
    try {
        & $packager -TargetDir $target -SkipBuild -SkipInstaller
    } catch {
        if ($_.Exception.Message -notmatch $Pattern) { throw }
        return
    }
    throw "Expected packaging to fail with '$Pattern'."
}

try {
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $packager))
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot '..\build-release.ps1') -Destination $packager
    foreach ($file in @('LICENSE', 'ATTRIBUTION.md', 'README.md', 'scripts/get-runtimes.ps1', 'crates/larp-ultrawide/CREDITS.txt',
        'crates/larp-gpu/d3d12ma/LICENSE.txt', 'crates/larp-gpu/d3d12ma/NOTICES.txt', 'crates/larp-gpu/src/upscaling/nis/LICENSE.txt', 'crates/larp-gpu/LICENSE-AMD.txt',
        'licenses/THIRD-PARTY.txt', 'third-party/opus-1.5.2/COPYING', 'third-party/libdeflate-1.27/COPYING', 'launcher/src/assets/fonts/OFL-Unbounded.txt',
        'launcher/src/assets/fonts/OFL.txt', 'launcher/src/assets/fonts/LICENSE-Yellowtail.txt')) {
        Set-FixtureFile $file 'fixture'
    }
    $package = 'name = "vikings-larp-launcher"' + "`n" + 'version = "1.2.3"'
    $lock = 'launcher/src-tauri/Cargo.lock'
    Set-FixtureFile 'launcher/src-tauri/Cargo.toml' "[package]`n$package"
    Set-FixtureFile $lock "version = 4`n[[package]]`n$package"
    Set-FixtureFile 'Cargo.toml' "[workspace]`nmembers = []`n[workspace.package]`nedition = `"2024`"`nversion = `"1.2.2`"`n[workspace.dependencies]`nx = `"1.2.3`""
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'launcher/src-tauri/tauri.conf.json' '{"version":"1.2.3"}'
    Set-FixtureFile 'CHANGELOG.md' "## Unreleased`n## 1.2.3 - Example"
    $rust = 'crates/larp-gpu/src/retired_shaders.rs'
    $list = 'const RETIRED: &[&str] = &['
    Set-FixtureFile $rust ($list + " // ignored`n" + '"aaaaaaaaaaaaaaaa.pixel",];')
    $shadow = '191ecaed66eea3b1.compute'
    $odName = "shader-replace/nvidia-od/$shadow.dxil"
    foreach ($shader in 'aaaaaaaaaaaaaaaa.pixel', 'bbbbbbbbbbbbbbbb.compute', $shadow) {
        Set-FixtureFile "shaders/replace/$shader.hlsl" 'fixture'
        Set-FixtureFile "target/shader-replace/$shader.dxil" ('0' * 32)
    }
    Set-FixtureFile "target/$odName" ('2' * 32)
    Set-FixtureFile 'target/shader-replace/nvidia-od/bbbbbbbbbbbbbbbb.compute.dxil' 'unrelated'
    $id = 'TEQUILA-BUILD-ID:aaaaaaaaaaaa-20260101000000;'
    Set-FixtureFile 'target/x86_64-pc-windows-msvc/release/vikings-larp.exe' $id
    Set-FixtureFile 'target/launcher/release/vikings-larp-launcher.exe' $id
    & git.exe init --quiet $fixture
    if ($LASTEXITCODE) { throw 'Fixture git init failed.' }
    # Ignore only the baseline files and outputs. New inputs must remain visible.
    $baseline = Get-ChildItem -LiteralPath $fixture -Recurse -File |
        ForEach-Object { $_.FullName.Substring($fixture.Length).Replace('\', '/') }
    Set-FixtureFile '.git/info/exclude' (($baseline + '/dist/') -join "`n")
    Set-FixtureFile 'dist/vikings-larp-Setup.exe' 'old installer'
    Set-FixtureFile 'dist/vikings-larp-win64.zip' 'old zip'
    Set-FixtureFile 'dist/vikings-larp-win64/README.md' 'old folder'
    $setup = Join-Path $fixture 'dist\vikings-larp-Setup.exe'
    $zip = Join-Path $fixture 'dist\vikings-larp-win64.zip'
    Assert-PackageFailure 'Versions disagree: Cargo\.toml=1\.2\.2'
    Set-FixtureFile 'Cargo.toml' "[workspace.package]`nversion = `"1.2.3`""
    # A missing installer tool must be diagnosed before dist is touched, even
    # in a checkout whose name contains wildcard characters.
    $oldNsis = $env:MAKENSIS
    try {
        $env:MAKENSIS = 'missing-' + [guid]::NewGuid().ToString('N') + '.exe'
        try {
            & $packager -TargetDir $target -SkipBuild
            throw 'Expected the installer preflight to fail.'
        } catch {
            if ($_.Exception.Message -notmatch 'MAKENSIS points to') { throw }
        }
    } finally {
        if ($null -eq $oldNsis) { Remove-Item -LiteralPath Env:MAKENSIS -ErrorAction SilentlyContinue }
        else { $env:MAKENSIS = $oldNsis }
    }

    $handle = [IO.File]::Open($setup, 'Open', 'Read', 'None')
    try { Assert-PackageFailure 'vikings-larp-Setup\.exe' } finally { $handle.Dispose() }
    if ([IO.File]::ReadAllText($zip) -ne 'old zip') { throw 'Published zip with locked installer.' }
    if ([IO.File]::ReadAllText((Join-Path $fixture 'dist\vikings-larp-win64\README.md')) -ne 'old folder') {
        throw 'Did not restore the previous folder with locked installer.'
    }
    & {
        # Dot-source only the fixture copy, in an isolated scope, to exercise
        # the real environment helper without invoking cargo, pnpm or NSIS.
        . $packager -TargetDir $target -SkipBuild -SkipInstaller
        # The launcher's pins, for the flat pack and with the NVIDIA variant: what shader_fingerprint_with
        # of launcher/src-tauri/src/system/pcsetup.rs gives for these files.
        $pins = (Get-ShaderPackDigest $shaderFiles @($shaderFiles.Keys -ne $shadowVariant)),
            (Get-ShaderPackDigest $shaderFiles @($shaderFiles.Keys))
        if ($pins[0] -ne '57578654625f041fb6a1181cf665691e6fcf8383a571e7efef131fa28563cff7' -or
            $pins[1] -ne 'a8ed23367cd897f92339525714387da45f1492bd6aeac4df863129fa4a5f1bec') { throw "Wrong shader pack digests: $pins" }
        # A library with the compiler's mark across the edge of two reads, one without it, and none at all.
        $trained = Join-Path $fixture 'target/trained.rlib'
        $plain = Join-Path $fixture 'target/plain.rlib'
        [IO.File]::WriteAllText($trained, ('x' * (4MB - 7)) + 'function_entry_count' + 'x')
        [IO.File]::WriteAllText($plain, ('x' * 4MB) + 'function_entry')
        Assert-TrainingData @($trained)
        foreach ($libraries in @(, @($trained, $plain)), @(, @())) {
            $message = try { Assert-TrainingData $libraries[0]; '' } catch { $_.Exception.Message }
            if ($message -notmatch 'training data') { throw "Training data not missed: '$message'" }
        }
        Remove-Item -LiteralPath $trained, $plain
        $key = 'VIKINGS_LARP_FIXTURE_' + [guid]::NewGuid().ToString('N')
        try {
            Invoke-Build $fixture @{ $key = '1' } {
                if ([Environment]::GetEnvironmentVariable($key) -ne '1') { throw 'Variable not set.' }
                $LASTEXITCODE = 0
            }
            if ($null -ne [Environment]::GetEnvironmentVariable($key)) { throw 'Absent variable became empty.' }
            [Environment]::SetEnvironmentVariable($key, 'prior')
            try {
                Invoke-Build $fixture @{ $key = $null } {
                    if ($null -ne [Environment]::GetEnvironmentVariable($key)) { throw 'Variable not removed.' }
                    throw 'Simulated command failure.'
                }
                throw 'Ignored command failure.'
            } catch {
                if ($_.Exception.Message -ne 'Simulated command failure.') { throw }
            }
            if ([Environment]::GetEnvironmentVariable($key) -ne 'prior') { throw 'Variable not restored.' }
        } finally {
            Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
        }
    }
    if (Test-Path -LiteralPath $setup) { throw 'Stale installer survived.' }
    $sums = [IO.File]::ReadAllText((Join-Path $fixture 'dist\SHA256SUMS.txt')).Trim()
    if ($sums -ne "$((Get-FileHash -LiteralPath $zip).Hash)  vikings-larp-win64.zip") { throw 'Incorrect sums.' }
    $archive = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $other = @($archive.Entries.FullName -notlike 'shader-replace/*')
        $expected = @('vikings-larp.exe', 'vikings-larp-launcher.exe', 'LICENSE', 'ATTRIBUTION.md', 'README.md',
            'CHANGELOG.md', 'scripts/get-runtimes.ps1', 'licenses/D3D12MA-LICENSE.txt',
            'licenses/D3D12MA-NOTICES.txt', 'licenses/VI-Ultrawide-CREDITS.txt', 'licenses/AMD-LICENSE.txt', 'licenses/NIS-LICENSE.txt',
            'licenses/Opus-LICENSE.txt', 'licenses/libdeflate-LICENSE.txt', 'licenses/Unbounded-LICENSE.txt',
            'licenses/Archivo-LICENSE.txt', 'licenses/Yellowtail-LICENSE.txt', 'licenses/THIRD-PARTY.txt')
        if (Compare-Object $expected $other) { throw "Unexpected packaged files: $other" }
        $shaders = @($archive.Entries.FullName -like 'shader-replace/*')
        $expected = @('shader-replace/bbbbbbbbbbbbbbbb.compute.dxil', "shader-replace/$shadow.dxil", $odName)
        if (Compare-Object $expected $shaders) {
            throw "Unexpected packaged shaders: $shaders"
        }
        $reader = [IO.StreamReader]::new($archive.GetEntry($odName).Open())
        try {
            if ($reader.ReadToEnd() -ne ('2' * 32)) { throw 'Wrong Blackwell shader in ZIP.' }
        } finally { $reader.Dispose() }
    } finally { $archive.Dispose() }

    $odPath = Join-Path $fixture "target/$odName"
    Remove-Item -LiteralPath $odPath
    Assert-PackageFailure 'incomplete or stale|nvidia-od'
    Set-FixtureFile "target/$odName" 'short'
    Assert-PackageFailure 'nvidia-od.*incomplete or stale'
    Set-FixtureFile "target/$odName" ('2' * 32)
    [IO.File]::SetLastWriteTimeUtc($odPath, [DateTime]::UtcNow.AddDays(-1))
    Assert-PackageFailure 'nvidia-od.*incomplete or stale'
    Set-FixtureFile "target/$odName" ('2' * 32)
    $extra = 'dist/vikings-larp-win64/shader-replace/nvidia-od/bbbbbbbbbbbbbbbb.compute.dxil'
    Set-FixtureFile $extra 'user file'
    Assert-PackageFailure 'Move .*nvidia-od.*bbbbbbbbbbbbbbbb'
    Remove-Item -LiteralPath (Join-Path $fixture $extra)
    & $packager -TargetDir $target -SkipBuild -SkipInstaller

    Set-FixtureFile $lock ("[[package]]`n$package" -replace '1\.2\.3', '1.2.4')
    Assert-PackageFailure 'Versions disagree: .*Cargo\.lock=1\.2\.4'
    Set-FixtureFile $lock ("[[package]]`n$package" -replace 'vikings-larp-launcher', 'other')
    Assert-PackageFailure 'Expected one vikings-larp-launcher package'
    Set-FixtureFile $lock "[[package]]`n$package"
    Set-FixtureFile 'launcher/package.json' '{}'
    Assert-PackageFailure 'Versions disagree'
    Set-FixtureFile 'launcher/package.json' '{"version":"1.2.3"}'
    foreach ($bad in 'missing', "$list];", ($list + '"aaaaaaaaaaaaaaaa.pixel", UNKNOWN];')) {
        Set-FixtureFile $rust $bad
        Assert-PackageFailure 'RETIRED'
    }
    Set-FixtureFile $rust ($list + '"aaaaaaaaaaaaaaaa.pixel"];')
    Set-FixtureFile 'launcher/src-tauri/icons/draft.png' 'unexpected'
    Assert-PackageFailure '\?\? launcher/src-tauri/icons/draft\.png'
    Remove-Item -LiteralPath (Join-Path $fixture 'launcher/src-tauri/icons/draft.png')
    Set-FixtureFile 'shaders/replace/local.hlsli' 'untracked'
    Assert-PackageFailure '\?\? shaders/replace/local\.hlsli'
    Set-FixtureFile 'target/shader-replace/bbbbbbbbbbbbbbbb.compute.dxil' ('1' * 32)
    Set-FixtureFile "target/shader-replace/$shadow.dxil" ('0' * 32)
    Set-FixtureFile "target/$odName" ('2' * 32)
    & $packager -TargetDir $target -SkipBuild -SkipInstaller -AllowDirty
    Write-Host 'Release packaging checks passed.'
} finally {
    if ((Test-Path -LiteralPath $fixture) -and (Resolve-Path -LiteralPath $fixture).ProviderPath -eq $fixture -and
        $fixture.StartsWith($temp, [StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $fixture -Recurse -Force
    }
}
