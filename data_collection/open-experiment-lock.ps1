function Open-ExperimentLock {
    param([Parameter(Mandatory)][string]$Path)

    while ($true) {
        try {
            return [IO.File]::Open($Path, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
        } catch [IO.IOException] {
            if (($_.Exception.HResult -band 65535) -ne 32) { throw }
            Start-Sleep -Seconds 5
        }
    }
}
