[CmdletBinding()]
param(
    [switch]$Window, [switch]$TestKit, [switch]$CupStacking, [switch]$Collect, [switch]$Keyboard, [switch]$TapAssist,
    [int]$RenderGpu = 0, [ValidateRange(1, 10000)][int]$Attempts = 3, [int]$Seed = 42,
    [double]$Sensitivity = 1.0, [ValidateSet('blue-low-low', 'blue-high-high')][string]$FillGap,
    [ValidateSet('act', 'diffusion', 'smolvla', 'xvla')][string]$Rollout, [string]$Checkpoint,
    [switch]$NativeRollout,
    [ValidateRange(1, 10000)][int]$RolloutRounds = 3, [string]$RolloutFrames,
    [ValidateRange(1, 10000)][int]$RolloutActionHorizon,
    [string]$VisionCupLocator, [switch]$VisionCupRandom, [string]$VisionCupOutput,
    [switch]$ProbeEval, [switch]$CollectEvalGaps, [ValidateRange(20, 40)][int]$TargetDemos = 20,
    [ValidateSet('lighting', 'blue-position')][string]$KeyboardEvalGap,
    [string]$CollectGridSource, [switch]$RelativeGrid, [switch]$V6Quotas, [string]$KeyboardGridProfile
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($KeyboardEvalGap) { $Keyboard = $true; $TapAssist = $true }
if ($KeyboardGridProfile) {
    $Keyboard = $true
    $TapAssist = $true
    $KeyboardGridProfile = (Resolve-Path -LiteralPath $KeyboardGridProfile).Path
}
if ($CollectGridSource) {
    $CollectEvalGaps = $true
    $CollectGridSource = (Resolve-Path -LiteralPath $CollectGridSource).Path
}
if ($RelativeGrid -and -not $CollectGridSource) { throw '-RelativeGrid requires -CollectGridSource.' }
if ($NativeRollout -and (-not $Rollout -or $RolloutFrames -or $RolloutActionHorizon)) {
    throw '-NativeRollout requires a rollout with the checkpoint defaults and no capture wrapper.'
}
if ($V6Quotas -and -not ($RelativeGrid -and $CollectGridSource)) { throw '-V6Quotas requires -RelativeGrid and -CollectGridSource.' }
if (($VisionCupRandom -or $VisionCupOutput) -and -not $VisionCupLocator) { throw 'Supply -VisionCupLocator.' }
if ($VisionCupLocator -and ($Rollout -or $Checkpoint -or $Collect -or $Keyboard -or $ProbeEval -or $CollectEvalGaps)) {
    throw 'Run the RGB cup policy in its own evaluation command.'
}

$root = $PSScriptRoot
$kitRoot = Join-Path $root 'kit-local'
$sharedRoot = Join-Path $root 'omni-local'
$env:OMNI_CONFIG_PATH = $sharedRoot
$env:TEMP = Join-Path $root 'temp'
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = Join-Path $root 'pip-cache'
$env:PYTHONNOUSERSITE = '1'
$env:PRIVACY_CONSENT = 'N'
New-Item -ItemType Directory -Force -Path $kitRoot, $sharedRoot, $env:TEMP | Out-Null

# The Omniverse-wide cache paths are independent of the Kit portable root.
$tomlRoot = $sharedRoot.Replace('\', '/')
@"
[paths]
data_root = "$tomlRoot/data"
cache_root = "$tomlRoot/cache"
logs_root = "$tomlRoot/logs"
"@ | Set-Content -Encoding utf8 (Join-Path $sharedRoot 'omniverse.toml')

if ($CupStacking -or $Collect -or $Keyboard -or $FillGap -or $Rollout -or $ProbeEval -or $CollectEvalGaps -or $VisionCupLocator) {
    $env:PAI_RENDER_GPU = $RenderGpu
    $env:XDG_CACHE_HOME = Join-Path $kitRoot 'cache'
    $env:TORCH_HOME = Join-Path $kitRoot 'cache/torch'
    $env:HF_HOME = Join-Path $kitRoot 'cache/huggingface'
    $env:CUDA_CACHE_PATH = Join-Path $kitRoot 'cache/cuda'
    $env:WARP_CACHE_PATH = Join-Path $kitRoot 'cache/warp'
    $env:MPLCONFIGDIR = Join-Path $kitRoot 'cache/matplotlib'
    $env:LEISAAC_ASSETS_ROOT = Join-Path $root 'leisaac/assets'
    $project = (Resolve-Path (Join-Path $root '..')).Path
    $env:PYTHONPATH = @(
        (Join-Path $project 'packages/simulator/src')
        (Join-Path $project 'dependencies/IsaacLab/source/isaaclab')
        (Join-Path $project 'dependencies/IsaacLab/source/isaaclab_assets')
        (Join-Path $project 'dependencies/IsaacLab/source/isaaclab_tasks')
        (Join-Path $root 'leisaac/source/leisaac')
    ) -join [IO.Path]::PathSeparator
    if ($Rollout) {
        if (-not $Checkpoint) { throw 'Specify the pretrained_model directory with -Checkpoint.' }
        $Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
        $captureArgs = @()
        if ($RolloutFrames) {
            $captureArgs = @('--capture-dir', $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RolloutFrames))
        }
    } elseif ($VisionCupLocator) {
        $VisionCupLocator = (Resolve-Path -LiteralPath $VisionCupLocator).Path
        $visionDir = if ($VisionCupOutput) {
            $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($VisionCupOutput)
        } else {
            Join-Path $root ('outputs/vision-policy/eval-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
        }
        $visionRounds = if ($VisionCupRandom) { [string]$RolloutRounds } else { '0' }
        $captureArgs = @('--vision-cup', $visionDir, $VisionCupLocator, $visionRounds)
    }
    $priorKitConsent = $env:OMNI_KIT_ACCEPT_EULA
    Push-Location $project
    try {

        $python = Join-Path $root '.venv/Scripts/python.exe'
        if ($ProbeEval -or $CollectEvalGaps) {
            $kitArgs = "--portable-root $kitRoot --/app/vulkan=false --/renderer/activeGpu=$RenderGpu --/renderer/multiGpu/enabled=false"
            if ($kitRoot -match '\s') {
                throw 'The course AppLauncher splits --kit_args on whitespace. Run from a portable path without spaces.'
            }
            $prefix = if ($V6Quotas) { 'sm-eval-v6-quotas' } elseif ($RelativeGrid) { 'sm-eval-relative4' } elseif ($CollectGridSource) { 'sm-eval-grid4' } elseif ($CollectEvalGaps) { 'sm-eval-gaps' } else { 'sm-eval' }
            $name = $prefix + '-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
            $output = Join-Path $root "outputs/eval-collection-probe/$name"
            New-Item -ItemType Directory -Path $output | Out-Null
            Write-Output "PROBE_OUTPUT $output"
            $target = 0
            $recordOptions = @()
            if ($CollectEvalGaps) {
                $target = $TargetDemos
                if (-not $PSBoundParameters.ContainsKey('Attempts')) { $Attempts = 2 * $target }
                if (-not $CollectGridSource -and $Attempts -lt $target) { throw '-Attempts must be at least -TargetDemos.' }
                $env:PAI_GRID_FILL_SOURCE = $CollectGridSource
                $env:PAI_RELATIVE_GRID = if ($RelativeGrid) { '1' } else { '0' }
                $env:PAI_V6_QUOTAS = if ($V6Quotas) { '1' } else { '0' }
                $env:HF_LEROBOT_HOME = Join-Path $root 'datasets'
                $env:HF_HUB_OFFLINE = '1'
                $env:WANDB_MODE = 'disabled'
                $repo = "local/cup-stacking-$name"
                $recordOptions = @('--record', '--use_lerobot_recorder', '--lerobot_dataset_repo_id', $repo)
                Write-Output "DATASET_OUTPUT $(Join-Path $env:HF_LEROBOT_HOME $repo)"
            }
            $gpuCsv = Join-Path $output 'vram.csv'
            $smi = (Get-Command nvidia-smi -CommandType Application).Source
            $gpuMonitor = Start-Process -FilePath $smi -ArgumentList @(
                '-i', '0', '--query-gpu=timestamp,name,memory.used,memory.total',
                '--format=csv,noheader,nounits', '-lms', '200', '-f', "`"$gpuCsv`""
            ) -WindowStyle Hidden -PassThru
            $timer = [Diagnostics.Stopwatch]::StartNew()
            try {
                $probeArgs = @(
                    '--task', 'HCIS-CupStacking-SingleArm-v0', '--headless', '--enable_cameras',
                    '--device', 'cuda:0', '--num_envs', '1', '--seed', $Seed, '--num_demos', $Attempts,
                    "--kit_args=$kitArgs"
                )
                if ($env:PAI_JOINT_FILL_REPLAY) {
                    $probeArgs += @('--step_hz', '240')
                }
                & $python -u (Join-Path $root 'probe_eval_collection.py') `
                    (Join-Path $project 'scripts/datagen/generate.py') (Join-Path $output 'attempts.jsonl') `
                    $target @probeArgs @recordOptions
            }
            finally {
                $timer.Stop()
                if (-not $gpuMonitor.HasExited) {
                    $gpuMonitor.Kill()
                    $gpuMonitor.WaitForExit()
                }
                [pscustomobject]@{wall_s = [Math]::Round($timer.Elapsed.TotalSeconds, 3); gpu_sample_ms = 200} |
                    ConvertTo-Json | Set-Content -Encoding utf8 (Join-Path $output 'runtime.json')
            }
        }
        elseif ($Rollout -or $VisionCupLocator) {
            $env:HF_HUB_OFFLINE = '1'
            $env:WANDB_MODE = 'disabled'
            $env:PYTHONUTF8 = '1'
            $kitArgs = "--portable-root $kitRoot --/app/vulkan=false --/renderer/activeGpu=$RenderGpu --/renderer/multiGpu/enabled=false"
            if ($kitRoot -match '\s') {
                throw 'The course AppLauncher splits --kit_args on whitespace. Run from a portable path without spaces.'
            }
            # The course parser requires a policy type and path; the vision wrapper handles these options itself.
            $parserType = if ($VisionCupLocator) { 'lerobot-act' } else { "lerobot-$Rollout" }
            $parserPath = if ($VisionCupLocator) { $VisionCupLocator } else { $Checkpoint }
            $rolloutArgs = @(
                '--task', 'eval/cup_stacking_eval.py', '--policy_type', $parserType,
                '--policy_checkpoint_path', $parserPath, '--device', 'cuda:0', '--num_envs', '1',
                '--seed', $Seed, '--eval_rounds', $RolloutRounds, '--headless', '--enable_cameras',
                "--kit_args=$kitArgs"
            )
            if ($PSBoundParameters.ContainsKey('RolloutActionHorizon')) {
                $rolloutArgs += '--policy_action_horizon', $RolloutActionHorizon
            }
            $rolloutScript = Join-Path $project 'scripts/rollout.py'
            if ($NativeRollout) {
                & $python -u $rolloutScript @rolloutArgs
            } elseif ($env:PAI_STOCK_LIGHT_TRACE) {
                & $python -u (Join-Path $root 'stock_light_eval.py') $rolloutScript $env:PAI_STOCK_LIGHT_TRACE @rolloutArgs
            } else {
                & $python -u (Join-Path $root 'rollout_policy.py') $rolloutScript @captureArgs @rolloutArgs
            }
        }
        elseif ($Collect -or $Keyboard -or $FillGap) {
            $env:HF_LEROBOT_HOME = Join-Path $root 'datasets'
            $env:HF_HUB_OFFLINE = '1'
            $env:WANDB_MODE = 'disabled'
            $method = if ($Keyboard) { 'keyboard' } else { 'state-machine' }
            if ($FillGap) { $method = "strict-$FillGap" }
            $name = "cup-stacking-$method-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
            $repoId = "local/$name"
            $kitArgs = "--portable-root $kitRoot --/app/vulkan=false --/renderer/activeGpu=$RenderGpu --/renderer/multiGpu/enabled=false"
            if ($kitRoot -match '\s') {
                throw 'The course AppLauncher splits --kit_args on whitespace. Run from a portable path without spaces.'
            }
            Write-Output "Local dataset: $(Join-Path $env:HF_LEROBOT_HOME $repoId)"
            $recordArgs = @(
                '--task', 'HCIS-CupStacking-SingleArm-v0',
                '--num_envs', '1', '--device', 'cuda:0', '--seed', $Seed,
                '--enable_cameras', '--record', '--use_lerobot_recorder',
                '--lerobot_dataset_repo_id', $repoId, "--kit_args=$kitArgs"
            )
            if ($Keyboard) {
                $script = Join-Path $project 'scripts/teleop.py'
                $recordArgs += '--teleop_device', 'keyboard', '--num_demos', '1', '--sensitivity', $Sensitivity
            }
            else {
                $script = Join-Path $project 'scripts/datagen/generate.py'
                $recordArgs += '--headless', '--num_demos', $Attempts
            }
            if ($FillGap) {
                $env:PAI_CUP_GAP = $FillGap
                & $python -u (Join-Path $root 'collect_gap.py') $script @recordArgs
            }
            elseif ($Keyboard -and $TapAssist) {
                $env:PAI_KEYBOARD_EVAL_GAP = $KeyboardEvalGap
                $env:PAI_KEYBOARD_GRID_PROFILE = $KeyboardGridProfile
                $env:PAI_KEYBOARD_TELEMETRY = Join-Path $root "$name-poses.jsonl"
                Write-Output "Keyboard poses: $env:PAI_KEYBOARD_TELEMETRY"
                if (-not $Window) {
                    $env:PAI_KEYBOARD_INBOX = Join-Path $root "$name-key.json"
                    Write-Output "Background keyboard input: $env:PAI_KEYBOARD_INBOX"
                    $recordArgs += '--headless'
                }
                & $python -u (Join-Path $root 'keyboard_tap.py') $script @recordArgs
            }
            else {
                & $python -u $script @recordArgs
            }
        }
        else {
            & $python -u (Join-Path $root 'smoke_cup.py')
        }
    }
    finally {
        $env:OMNI_KIT_ACCEPT_EULA = $priorKitConsent
        Pop-Location
    }
    return
}

$exe = Join-Path $root '.venv/Scripts/isaacsim.exe'
$experience = if ($TestKit) { 'omni.app.mini' } else { 'isaacsim.exp.compatibility_check' }

$kitArgs = @($experience, '--portable-root', $kitRoot)
if ($TestKit -or -not $Window) {
    $kitArgs += '--no-window', '--/app/quitAfter=100'
}

Push-Location $root
try {
    & $exe @kitArgs
}
finally {
    Pop-Location
}
