# Run from the project root, once the 28-bucket training receipt is present.
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$run = 'weights/task6'
$py = '.\.venv\Scripts\python.exe'
$trained = Get-Content -Raw -LiteralPath "$run/training.json" | ConvertFrom-Json
if ($trained.configs.PSObject.Properties.Name.Count -ne 28) { throw 'Training receipt is incomplete' }
$expected = $trained.weights_sha256
if ((Get-FileHash -LiteralPath "$run/params.json").Hash -ne $expected) { throw 'Candidate weights digest mismatch' }
if (-not (Test-Path -LiteralPath "$run/holdout.json")) {
    & $py -u src/task6.py --stage holdout *> "$run/holdout.log"
    if ($LASTEXITCODE -ne 0) { throw 'Holdout failed; see holdout.log' }
}
$frozen = Get-Content -Raw -LiteralPath "$run/holdout.json" | ConvertFrom-Json
if ($frozen.weights_sha256 -ne $expected -or $frozen.rows.Count -ne 112) { throw 'Holdout is incomplete or stale' }
Copy-Item -LiteralPath "$run/params.json" -Destination 'weights/params.json'
& $py src/export_rust.py *> "$run/export.log"
if ($LASTEXITCODE -ne 0) { throw 'Export failed; see export.log' }
rustc --edition=2024 -O -Dwarnings submission/main.rs -o submission/main.exe *> "$run/rustc.log"
if ($LASTEXITCODE -ne 0) { throw 'Rust compile failed; see rustc.log' }
& $py -u src/verify_task6.py --receipt "$run/alignment.json" *> "$run/alignment.log"
if ($LASTEXITCODE -ne 0) { throw 'Alignment failed; see alignment.log' }
& $py -u -m unittest discover -s src -p 'test_*.py' *> "$run/unittest.log"
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed; see unittest.log' }
$root = (Get-Location).Path
$pre = Get-Content -Raw -LiteralPath 'weights/Task6_protected_before.json' | ConvertFrom-Json
$audit = @($pre | ForEach-Object {
    $post = (Get-FileHash -LiteralPath $_.Path).Hash
    if ($post -ne $_.Hash) { throw "Protected file hash changed: $($_.Path)" }
    [pscustomobject]@{
        path = [IO.Path]::GetRelativePath($root, $_.Path).Replace('\','/')
        before = $_.Hash
        after = $post
    }
})
$audit | ConvertTo-Json | Set-Content -LiteralPath "$run/protected_sha256.json" -Encoding utf8
& $py src/report_task6.py
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed' }
