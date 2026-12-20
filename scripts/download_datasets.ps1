<#
 Downloads SumMe (and shows where to get TVSum) into data\datasets. Run manually from the repository root:
   powershell -ExecutionPolicy Bypass -File scripts\download_datasets.ps1 -Dataset summe
 Nothing here runs automatically and nothing is committed (data\ is git-ignored).
 Read each dataset's terms first (README.md, 'Datasets').
#>
param([ValidateSet("summe","tvsum")][string]$Dataset = "summe")
$ErrorActionPreference = "Stop"
$root = Join-Path (Get-Location) "data\datasets"
New-Item -ItemType Directory -Force -Path $root | Out-Null
if ($Dataset -eq "summe") {
    $zip = Join-Path $root "SumMe.zip"
    Invoke-WebRequest -Uri "https://data.vision.ee.ethz.ch/cvl/SumMe/SumMe.zip" -OutFile $zip
    Expand-Archive -Path $zip -DestinationPath (Join-Path $root "summe") -Force
    Write-Host "SumMe extracted to $root\summe"
} else {
    Write-Host "TVSum: videos and annotations are distributed by the authors."
    Write-Host "  Official repository : https://github.com/yalesong/tvsum"
    Write-Host "  Official download   : http://people.csail.mit.edu/yalesong/tvsum/"
    Write-Host "Download ydata-tvsum50-v1_1.zip from the official page into $root, then run:"
    Write-Host "  Expand-Archive $root\ydata-tvsum50-v1_1.zip -DestinationPath $root\tvsum -Force"
    Write-Host "(the folder must contain ydata-tvsum50-anno.tsv and a video\ folder with the .mp4 files)"
}
