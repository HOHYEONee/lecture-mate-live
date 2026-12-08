function Test-CluePython([string]$Executable, [string[]]$LauncherArgs, [switch]$Venv) {
    if (-not (Get-Command $Executable -CommandType Application -ErrorAction SilentlyContinue)) { return $false }
    try {
        $check = "sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8"
        if ($Venv) { $check += ' and sys.prefix != sys.base_prefix' }
        & $Executable @LauncherArgs -c "import struct, sys; sys.exit(0 if $check else 1)" 2>$null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Find-CluePython([string]$Preferred) {
    if ($Preferred) {
        if (Test-CluePython $Preferred) { return @{ Exe = $Preferred; Arguments = @() } }
        return
    }
    if (Test-CluePython 'py.exe' @('-3.12')) {
        return @{ Exe = 'py.exe'; Arguments = @('-3.12') }
    }
    $paths = @((Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue).Source)
    foreach ($hive in @('HKCU:', 'HKLM:')) {
        try {
            $paths += Get-ItemPropertyValue "$hive\Software\Python\PythonCore\3.12\InstallPath" 'ExecutablePath' -ErrorAction Stop
        } catch {}
    }
    foreach ($path in $paths) {
        if ($path -and $path -notlike '*\Microsoft\WindowsApps\*' -and (Test-CluePython $path)) {
            return @{ Exe = $path; Arguments = @() }
        }
    }
}

function Start-ClueEvaluation([scriptblock]$Probe, [scriptblock]$Confirm, [scriptblock]$Install, [scriptblock]$Launch) {
    $status = & $Probe
    if ($status.issues.Count -gt 0) {
        if (-not (& $Confirm $status)) { return }
        & $Install $status
        $status = & $Probe
        if ($status.issues.Count -gt 0) {
            throw "공통 환경 검사에 실패했습니다.`n$($status.issues -join "`n")"
        }
    }
    & $Launch
}
