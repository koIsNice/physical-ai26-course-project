param([ValidatePattern('^[a-z0-9-]+$')][string]$Batch='pilot')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$root=$PSScriptRoot
$report=Join-Path $root 'outputs/control-settings-hotfix'
$runName="outputs/control-settings-hotfix/$Batch"
$run=Join-Path $root $runName
$repo="cup-stacking-control10-$Batch"
$dataset=Join-Path $root "datasets/local/$repo"
$python=Join-Path $root '.venv/Scripts/python.exe'
$env:PAI_VERIFY_CONTROL_HOTFIX='1'
$env:PAI_JOINT_FILL_REPLAY=Join-Path $report "$Batch.json"
$profileList=Join-Path $report "$Batch-profiles.json"
$manifest=Get-Content -LiteralPath $env:PAI_JOINT_FILL_REPLAY -Raw | ConvertFrom-Json
$final=Join-Path $report "$Batch-status.json"
Push-Location $root
try {
    $expected='60e3e6ec4c347115e1da25fcbc75410c79f1bafd'
    git -C .. merge-base --is-ancestor $expected HEAD
    if ($LASTEXITCODE -ne 0) { throw 'Unexpected course checkout.' }
    $fields='packages/simulator/src/simulator/tasks/template/single_arm_franka_cfg.py','packages/simulator/src/simulator/utils/control.py','scripts/rollout.py'
    if (git -C .. diff $expected -- @fields) { throw 'Course control settings or rollout have pending local edits.' }
    $attempts=Join-Path $run 'attempts.jsonl'
    if (-not (Test-Path $attempts)) {
        $mode=@{}
        if ($manifest.recipe -eq 'placement') { $mode.PlacementRecovery=$true }
        if ($manifest.recipe -eq 'low-placement') { $mode.PlacementRecovery=$true; $mode.LowPlacementPilot=$true }
        if ($manifest.recipe -in @('placement','low-placement') -or
            @($manifest.profiles | Where-Object { $_.variant -match '^hotfix-[3-9][0-9]*$' }).Count) {
            $env:PAI_HOTFIX_COLLECTION_EXTRA_STEPS='360'
        }
        if ($manifest.recipe -in @('grasp','grasp-waypoints')) { $mode.GraspRecovery=$true }
        if ($manifest.recipe -eq 'grasp-waypoints') { $mode.GraspWaypoints=$true; $mode.GraspDiagonalX=$true }
        ./run-v7-teacher.ps1 -Stage collect -PinnedProfiles $profileList -RunDirectory $runName -TeacherDataset $repo @mode
    }
    $rows=@(Get-Content -LiteralPath $attempts | ForEach-Object { ConvertFrom-Json $_ })
    $expectedCount=@($manifest.profiles).Count
    if ($rows[0].reset_rerenders -ne 5 -or $rows.Count -ne $expectedCount + 1) { throw 'Unexpected rerender count or incomplete attempts.' }
    if (@($rows | Select-Object -Skip 1 | Where-Object {
        $_.physx_joint_damping.Count -ne 9 -or @($_.physx_joint_damping | Where-Object { $_ -ne 10 }).Count
    }).Count) { throw 'Franka damping did not match the patched environment.' }
    $accepted=@($rows | Select-Object -Skip 1 | Where-Object accepted).Count
    if ($accepted) { & $python -u verify_eval_collection.py $dataset $attempts }
    [ordered]@{phase='verified'; accepted=$accepted; attempted=$expectedCount; source=$dataset; attempts=$attempts; course_commit=$expected} |
        ConvertTo-Json | Set-Content -LiteralPath $final -Encoding utf8
} catch {
    [ordered]@{phase='error'; message=$_.Exception.Message; source=$dataset} |
        ConvertTo-Json | Set-Content -LiteralPath $final -Encoding utf8
    throw
} finally {
    Pop-Location
}
