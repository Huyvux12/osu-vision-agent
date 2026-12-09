$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$localRustBin = "$root\data\.rust\bin"
$cargoArgs = @($args)

if (Test-Path $localRustBin) {
    $env:PATH = "$localRustBin;$root\data\.rust\lib\rustlib\x86_64-pc-windows-gnu\bin;$env:PATH"
    $env:CARGO_HOME = "$root\data\.cargo"
    $hasTarget = $false
    foreach ($a in $cargoArgs) {
        if ($a -eq "--target" -or $a -like "--target=*") {
            $hasTarget = $true
            break
        }
    }
    if (-not $hasTarget) {
        $cargoArgs = @("--target", "x86_64-pc-windows-gnullvm") + $cargoArgs
    }
}

if ($env:SSL_CERT_FILE) {
    $env:CARGO_HTTP_CAINFO = $env:SSL_CERT_FILE
    $env:CARGO_HTTP_CHECK_REVOKE = "false"
}

Push-Location $PSScriptRoot
try {
    & cargo build --release @cargoArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
