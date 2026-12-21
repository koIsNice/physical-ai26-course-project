[CmdletBinding()]
param(
    [ValidateSet('collect')][string]$Stage = 'collect',
    [string]$RunDirectory = 'outputs/v7-teacher',
    [string]$TeacherDataset = 'cup-stacking-teacher-seated-v7',
    [int]$RenderGpu = 0,
    [switch]$PlacementRecovery,
    [switch]$LowPlacementPilot,
    [string]$LowPlacementReplay,
    [string]$PinnedProfiles,
    [switch]$GraspRecovery,
    [switch]$GraspWaypoints,
    [switch]$GraspDiagonalX,
    [ValidatePattern('^[1-4],[1-4]$')][string]$GraspLightCell,
    [ValidatePattern('^[1-4],[1-4]$')][string]$GraspSkipRelative,
    [ValidateRange(16,64)][int]$GraspDemos = 32
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$root = $PSScriptRoot
$run = Join-Path $root $RunDirectory
$base = Join-Path $root 'datasets/local/cup-stacking-v6-79-verified'
$python = Join-Path $root '.venv/Scripts/python.exe'
$kit = Join-Path $root 'kit-local'
$course = (Resolve-Path (Join-Path $root '..')).Path
$dataset = 'cup-stacking-v7-119-verified'
$tag = 'v7-teacher-119-epoch134'
if ($env:OMNI_KIT_ACCEPT_EULA -ne 'YES') { throw 'Review the NVIDIA license and explicitly set OMNI_KIT_ACCEPT_EULA if accepted.' }
$env:OMNI_CONFIG_PATH = Join-Path $root 'omni-local'
$env:TEMP = Join-Path $root 'temp'
$env:TMP = $env:TEMP
$env:PRIVACY_CONSENT = 'N'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:WANDB_MODE = 'disabled'
$env:HF_HOME = Join-Path $kit 'cache/huggingface'
$env:HF_DATASETS_CACHE = Join-Path $root 'hf-ds'
$env:HF_LEROBOT_HOME = Join-Path $root 'datasets'
$env:TORCH_HOME = Join-Path $kit 'cache/torch'
$env:CUDA_CACHE_PATH = Join-Path $kit 'cache/cuda'
$env:XDG_CACHE_HOME = Join-Path $kit 'cache'
$env:WARP_CACHE_PATH = Join-Path $kit 'cache/warp'
$env:LEISAAC_ASSETS_ROOT = Join-Path $root 'leisaac/assets'
$env:PYTHONPATH = @(
    (Join-Path $course 'packages/simulator/src'),
    (Join-Path $course 'dependencies/IsaacLab/source/isaaclab'),
    (Join-Path $course 'dependencies/IsaacLab/source/isaaclab_assets'),
    (Join-Path $course 'dependencies/IsaacLab/source/isaaclab_tasks'),
    (Join-Path $root 'leisaac/source/leisaac')
) -join [IO.Path]::PathSeparator
if ($kit -match '\s') { throw 'The course launcher requires a path without whitespace.' }
$kitArgs = "--portable-root $kit --/app/vulkan=false --/renderer/activeGpu=$RenderGpu --/renderer/multiGpu/enabled=false"

if ($Stage -eq 'collect') {
    if ($LowPlacementPilot -and -not $PlacementRecovery) { throw '-LowPlacementPilot requires -PlacementRecovery.' }
    if ($LowPlacementReplay -and -not $LowPlacementPilot) { throw '-LowPlacementReplay requires -LowPlacementPilot.' }
    if ($PinnedProfiles -and $LowPlacementReplay) {
        throw 'Choose one pinned collection input.'
    }
    if ($GraspWaypoints -and -not $GraspRecovery) { throw '-GraspWaypoints requires -GraspRecovery.' }
    if ($GraspDiagonalX -and -not $GraspWaypoints) { throw '-GraspDiagonalX requires -GraspWaypoints.' }
    if (($GraspLightCell -or $GraspSkipRelative) -and -not $GraspRecovery) {
        throw 'Single-cell collection requires -GraspRecovery.'
    }
    if ($GraspRecovery -and ($PlacementRecovery -or (-not $PinnedProfiles -and $GraspDemos % 16 -ne 0))) {
        throw 'Grasp recovery requires a separate run and a multiple of 16 demos when sampling starts.'
    }
    New-Item -ItemType Directory -Path $run | Out-Null
    $teacher = Join-Path $root 'outputs/vision-policy/locator-held-seated.json'
    $target = '40'
    $seed = '83176'
    $maxAttempts = '120'
    if ($PlacementRecovery) {
        $base = Join-Path $root 'datasets/local/cup-stacking-v7-119-verified'
        $target = '16'
        $seed = '89423'
    }
    if ($LowPlacementPilot) {
        $base = Join-Path $root 'datasets/local/cup-stacking-v9-grasp-135'
        $target = '4'
        $seed = '96119'
        $maxAttempts = '12'
    }
    $pinned = if ($LowPlacementReplay) { $LowPlacementReplay } else { $PinnedProfiles }
    if ($pinned) {
        $pinned = (Resolve-Path -LiteralPath $pinned).Path
        $profiles = @(Get-Content -LiteralPath $pinned -Raw | ConvertFrom-Json)
        if ($profiles.Count -lt 1) { throw 'The pinned collection needs at least one start.' }
        $target = [string]$profiles.Count
        $maxAttempts = $target
    }
    if ($GraspRecovery) {
        $base = Join-Path $root 'datasets/local/cup-stacking-v7-119-verified'
        if (-not $pinned) { $target = [string]$GraspDemos }
        $seed = '92481'
    }
    if ($GraspLightCell) {
        $target = '1'
        $seed = '92513'
    }
    $collectArgs = @(
        (Join-Path $course 'scripts/datagen/generate.py'), $run, $teacher, $base, $target,
        '--task', 'HCIS-CupStacking-SingleArm-v0', '--num_demos', $maxAttempts, '--num_envs', '1', '--seed', $seed,
        '--device', 'cuda:0', '--headless', '--enable_cameras', '--record', '--use_lerobot_recorder',
        '--lerobot_dataset_repo_id', "local/$TeacherDataset", "--kit_args=$kitArgs"
    )
    $oldRecovery = $env:PAI_RECOVERY_COLLECTION
    $oldLowPlacement = $env:PAI_LOW_PLACEMENT_COLLECTION
    $oldLowReplay = $env:PAI_LOW_PLACEMENT_REPLAY
    $oldGraspRecovery = $env:PAI_GRASP_RECOVERY_COLLECTION
    $oldWaypoints = $env:PAI_GRASP_RECOVERY_WAYPOINTS
    $oldDiagonalX = $env:PAI_GRASP_RECOVERY_DIAGONAL_X
    $oldGraspLight = $env:PAI_GRASP_SINGLE_LIGHT
    $oldGraspRelative = $env:PAI_GRASP_SKIP_RELATIVE
    $env:PAI_RECOVERY_COLLECTION = if ($PlacementRecovery) { '1' } else { $null }
    $env:PAI_LOW_PLACEMENT_COLLECTION = if ($LowPlacementPilot) { '1' } else { $null }
    $env:PAI_LOW_PLACEMENT_REPLAY = $pinned
    $env:PAI_GRASP_RECOVERY_COLLECTION = if ($GraspRecovery) { '1' } else { $null }
    $env:PAI_GRASP_RECOVERY_WAYPOINTS = if ($GraspWaypoints) { '1' } else { $null }
    $env:PAI_GRASP_RECOVERY_DIAGONAL_X = if ($GraspDiagonalX) { '1' } else { $null }
    $env:PAI_GRASP_SINGLE_LIGHT = $GraspLightCell
    $env:PAI_GRASP_SKIP_RELATIVE = $GraspSkipRelative
    $simulationLock = $null
    Push-Location $course
    try {
        if ($LowPlacementPilot -or $PinnedProfiles) {
            . (Join-Path $root 'open-experiment-lock.ps1')
            $simulationLock = Open-ExperimentLock (Join-Path $root 'outputs/goal-simulation.lock')
        }
        & $python -u (Join-Path $root 'collect_v7_teacher.py') @collectArgs *> (Join-Path $run 'collection.log')
    } finally {
        if ($null -ne $simulationLock) { $simulationLock.Dispose() }
        $env:PAI_RECOVERY_COLLECTION = $oldRecovery
        $env:PAI_LOW_PLACEMENT_COLLECTION = $oldLowPlacement
        $env:PAI_LOW_PLACEMENT_REPLAY = $oldLowReplay
        $env:PAI_GRASP_RECOVERY_COLLECTION = $oldGraspRecovery
        $env:PAI_GRASP_RECOVERY_WAYPOINTS = $oldWaypoints
        $env:PAI_GRASP_RECOVERY_DIAGONAL_X = $oldDiagonalX
        $env:PAI_GRASP_SINGLE_LIGHT = $oldGraspLight
        $env:PAI_GRASP_SKIP_RELATIVE = $oldGraspRelative
        Pop-Location
    }
    if ($pinned) {
        $attempts = Join-Path $run 'attempts.jsonl'
        if (-not (Test-Path -LiteralPath $attempts) -or @(Get-Content -LiteralPath $attempts).Count -ne ($profiles.Count + 1)) {
            throw "Pinned collection ended before all attempts were recorded. See $run."
        }
    }
    return
}
