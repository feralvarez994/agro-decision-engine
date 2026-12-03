<#
.SYNOPSIS
    Weekly flow: download, load, build, validate, test and log the forecasts.

.DESCRIPTION
    Runs every step in order from the project root and stops at the first
    one that fails. It never commits or pushes: after a successful run,
    commit forecasts/forecast_log.csv yourself.

    Needs the environment variable SILO_EMAIL (SILO asks for an email as
    the user name):  $env:SILO_EMAIL = "you@example.com"

.PARAMETER SkipForecast
    Run every step except make_forecasts.py (to refresh and check the data
    without logging anything).

.EXAMPLE
    .\scripts\run_weekly.ps1
    .\scripts\run_weekly.ps1 -SkipForecast
#>
param(
    [switch]$SkipForecast
)

$ErrorActionPreference = 'Stop'

function Invoke-Step {
    param(
        [Parameter(Mandatory)][string]$Label,
        [Parameter(Mandatory)][string[]]$Command
    )
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    $exe = $Command[0]
    $arguments = @($Command | Select-Object -Skip 1)
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Label (exit code $LASTEXITCODE)"
    }
}

if (-not $env:SILO_EMAIL) {
    throw 'Missing environment variable SILO_EMAIL. Set it with: $env:SILO_EMAIL = "you@example.com"'
}

Set-Location (Split-Path -Parent $PSScriptRoot)

$steps = @(
    @('SILO climate: download',          'python', 'src/ingest/silo.py'),
    @('SILO climate: load',              'python', 'src/load/to_duckdb.py'),
    @('MLA EYCI: download',              'python', 'src/ingest/mla_indicators.py'),
    @('MLA EYCI: load',                  'python', 'src/load/mla_to_duckdb.py'),
    @('MLA heavy steer: download',       'python', 'src/ingest/mla_heavy_steer.py'),
    @('MLA heavy steer: load',           'python', 'src/load/mla_heavy_steer_to_duckdb.py'),
    @('MLA market reports: download',    'python', 'src/ingest/mla_market_reports.py'),
    @('MLA market reports: load',        'python', 'src/load/mla_market_to_duckdb.py'),
    @('RBA AUD/USD: download',           'python', 'src/ingest/rba_fx.py'),
    @('RBA AUD/USD: load',               'python', 'src/load/rba_to_duckdb.py'),
    @('Weekly tables',                   'python', 'src/transform/build_weekly.py'),
    @('Validator',                       'python', 'src/checks/validate_pipeline.py'),
    @('Tests',                           'python', '-m', 'pytest', 'tests', '-q')
)
if (-not $SkipForecast) {
    $steps += , @('Forecast log',        'python', 'src/forecast/make_forecasts.py')
}

foreach ($step in $steps) {
    Invoke-Step -Label $step[0] -Command ($step | Select-Object -Skip 1)
}

Write-Host "`nAll steps finished." -ForegroundColor Green
if ($SkipForecast) {
    Write-Host 'Forecasts were skipped (-SkipForecast); nothing to commit.'
} else {
    Write-Host 'Review and commit the log yourself:'
    Write-Host '  git add forecasts/forecast_log.csv'
    Write-Host '  git commit -m "Log forecasts for the week of YYYY-MM-DD"'
}
