$ErrorActionPreference = 'Stop'
$clueRoot = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'windows-python.ps1')
Add-Type -AssemblyName System.Windows.Forms

$clueLogDir = Join-Path $clueRoot '.cache\evaluation-launcher'
$cluePython = Join-Path $clueRoot '.venv312\Scripts\python.exe'
$cluePythonw = Join-Path $clueRoot '.venv312\Scripts\pythonw.exe'
$clueSetup = Join-Path $PSScriptRoot 'setup-demo.ps1'
$clueBootstrapLock = $null
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

function Get-CommonStatus {
    if (-not (Test-CluePython $cluePython -Venv)) {
        return @{ issues = @('Python 3.12 x64 가상환경을 준비해야 합니다.'); repair_qt = $false }
    }
    $output = & $cluePython -m scripts.evaluation_environment common
    if ($LASTEXITCODE -ne 0) { throw '공통 환경을 검사하지 못했습니다. 설치 로그와 Python 가상환경을 확인하세요.' }
    $status = $output | ConvertFrom-Json
    if (-not (Test-Path -LiteralPath $cluePythonw -PathType Leaf)) {
        $status.issues = @($status.issues) + '가상환경의 pythonw.exe가 누락되었습니다.'
    }
    return $status
}

Push-Location -LiteralPath $clueRoot
try {
    New-Item -ItemType Directory -Force -Path $clueLogDir | Out-Null
    try {
        $clueBootstrapLock = [IO.File]::Open((Join-Path $clueLogDir 'bootstrap.lock'), 'OpenOrCreate', 'Write', 'None')
    } catch [System.IO.IOException] {
        throw '평가 런처가 이미 실행 환경을 확인 중입니다.'
    }
    try {
        $guard = [IO.File]::Open((Join-Path $clueRoot '.cache\setup.lock'), 'OpenOrCreate', 'Write', 'None')
        $guard.Dispose()
    } catch [System.IO.IOException] {
        throw 'CLUE 설치가 진행 중입니다. 설치를 마치고 다시 더블클릭하세요.'
    }
    if (-not (Test-CluePython $cluePython -Venv) -and -not (Find-CluePython)) {
        $choice = [Windows.Forms.MessageBox]::Show(
            "Python 3.12 x64를 찾을 수 없습니다. 공식 Windows 다운로드 페이지에서 Python 3.12 (64-bit) 설치 파일을 받고 Python Launcher를 포함해 설치하세요. 설치 후 이 파일을 다시 더블클릭하세요.`n`n다운로드 페이지를 열까요?",
            'CLUE 평가 런처', 'YesNo', 'Information')
        if ($choice -eq 'Yes') { Start-Process 'https://www.python.org/downloads/windows/' }
        exit
    }

    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $clueInstallLog = Join-Path $clueLogDir "common-setup-$stamp.log"
    Start-ClueEvaluation -Probe { Get-CommonStatus } -Confirm {
        param($state)
        $details = $state.issues -join "`n"
        $choice = [Windows.Forms.MessageBox]::Show(
            "공통 실행 환경을 준비할까요? .venv312에 필요한 PySide6와 런처 패키지를 설치합니다. 기존에 호환되는 항목은 재사용합니다.`n`n$details",
            'CLUE 평가 런처', 'YesNo', 'Question')
        return $choice -eq 'Yes'
    } -Install {
        param($state)
        $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $clueSetup + '"'),
                       '-FromLauncher', '-EvaluationCommon', '-LogPath', ('"' + $clueInstallLog + '"'))
        if ($state.repair_qt) { $arguments += '-RepairQt' }
        $setup = Start-Process powershell.exe -ArgumentList $arguments -WindowStyle Normal -Wait -PassThru
        if ($setup.ExitCode -ne 0) { throw "공통 환경 설치 실패 (종료 코드 $($setup.ExitCode)). 설치 로그의 단계와 인터넷 연결, 폴더 권한, 디스크 공간을 확인하고 다시 실행하세요.`n$clueInstallLog" }
    } -Launch {
        $clueGuiErrors = Join-Path $clueLogDir "gui-$stamp-error.log"
        $clueGui = Start-Process -FilePath $cluePythonw -ArgumentList @('-m', 'scripts.evaluation_launcher') `
            -WorkingDirectory $clueRoot -WindowStyle Normal -PassThru `
            -RedirectStandardOutput (Join-Path $clueLogDir "gui-$stamp.log") `
            -RedirectStandardError $clueGuiErrors
        $clueBootstrapLock.Dispose()
        $clueBootstrapLock = $null
        if ($clueGui.WaitForExit(1200) -and $null -ne $clueGui.ExitCode -and $clueGui.ExitCode -notin @(0, 2)) {
            throw "모드 선택 창을 열지 못했습니다 (종료 코드 $($clueGui.ExitCode)). Qt 및 Windows 실행 환경을 확인하고 다시 실행하세요.`n$clueGuiErrors"
        }
    }
} catch {
    try { Add-Content -LiteralPath (Join-Path $clueLogDir 'bootstrap.log') -Encoding UTF8 -Value "$(Get-Date -Format o) $_" } catch {}
    [Windows.Forms.MessageBox]::Show("$($_.ToString())`n`n로그 폴더 $clueLogDir", 'CLUE 평가 런처', 'OK', 'Error') | Out-Null
    exit 1
} finally {
    if ($clueBootstrapLock) { $clueBootstrapLock.Dispose() }
    Pop-Location
}
