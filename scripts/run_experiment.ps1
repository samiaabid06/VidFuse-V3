<#
 Reproducible TVSum or SumMe experiment: prepare features -> train every fold -> results in data\runs.
   powershell -ExecutionPolicy Bypass -File scripts\run_experiment.ps1 -Dataset tvsum
 Needs the datasets under data\datasets (see scripts\download_datasets.ps1) and the .venv active.
 Optional training: uploads never depend on it.
#>
param([ValidateSet("summe","tvsum")][string]$Dataset = "tvsum", [int]$Epochs = 60)
$ErrorActionPreference = "Stop"
$repo = Get-Location
Push-Location backend
python -m app.ml.prepare_dataset --dataset $Dataset --root "$repo\data\datasets\$Dataset" --output-dir "$repo\data\features\$Dataset" --convert-unsupported
python -m app.ml.train --dataset $Dataset --features-dir "$repo\data\features\$Dataset" --output-dir "$repo\data\runs\$Dataset" --epochs $Epochs --all-folds
Pop-Location
Write-Host "Metrics: data\runs\$Dataset\cv_summary.json (fold details in fold*\results.json)"
