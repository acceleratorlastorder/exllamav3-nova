# Use the same numeric preset as the Linux launcher in this PowerShell process.
foreach ($line in Get-Content -LiteralPath (Join-Path $PSScriptRoot 'sm86.env')) {
    if ($line -match '^\s*(#.*)?$') { continue }
    if ($line -cnotmatch '^export (EXL3_[A-Z0-9_]+)=([0-9]+)$') {
        throw "Unexpected entry in sm86.env: $line"
    }
    [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
}
