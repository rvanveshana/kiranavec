$ErrorActionPreference = "Stop"
$limit = 450
$violations = @()
$roots = @("src", "tests", "tools")
foreach ($r in $roots) {
    if (-not (Test-Path $r)) { continue }
    Get-ChildItem -Path $r -Recurse -File | Where-Object { $_.Extension -in @(".krn", ".ps1") } | ForEach-Object {
        if ($_.Extension -eq ".krn") {
            $lines = (Get-Content $_.FullName | Where-Object { $_.TrimStart() -notlike '##*' }).Count
        } else {
            $lines = (Get-Content $_.FullName).Count
        }
        if ($lines -gt $limit) {
            $violations += [PSCustomObject]@{ File = $_.FullName; Lines = $lines; Limit = $limit }
        }
    }
}
if ($violations.Count -gt 0) {
    $violations | Format-Table -AutoSize
    exit 1
}
Write-Host "All kiranavec files satisfy the $limit-line budget."
