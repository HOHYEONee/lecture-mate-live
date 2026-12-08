param(
    [switch]$CpuOnly,
    [switch]$SkipModels,
    [switch]$FromLauncher,
    [switch]$ModelsOnly,
    [switch]$EvaluationCommon,
    [switch]$EvaluationRuntime,
    [switch]$RepairQt,
    [string]$PythonExecutable,
    [string]$PaddleWheel,
    [string]$LogPath
)

$ErrorActionPreference = 'Stop'
$clueRoot = Split-Path -Parent $PSScriptRoot
$cluePython = Join-Path $clueRoot '.venv312\Scripts\python.exe'
$cluePythonw = Join-Path $clueRoot '.venv312\Scripts\pythonw.exe'
. (Join-Path $PSScriptRoot 'windows-python.ps1')

function Initialize-ClueVenv {
    if (Test-CluePython $cluePython -Venv) {
        if (-not (Test-Path -LiteralPath $cluePythonw -PathType Leaf)) {
            Write-Host '가상환경의 Python 실행 파일을 복구합니다.'
            Invoke-CluePython -m venv --upgrade .venv312
        }
        return
    }

    $clueBase = Find-CluePython $PythonExecutable
    if (-not $clueBase) {
        throw 'Python 3.12 x64를 찾을 수 없습니다. python.org에서 Python 3.12 x64와 Python Launcher를 설치한 뒤 다시 실행하세요.'
    }
    if (Test-Path -LiteralPath .venv312) {
        $clueBackup = '.venv312.invalid-' + [Guid]::NewGuid().ToString('N')
        Rename-Item -LiteralPath .venv312 -NewName $clueBackup
        Write-Host "사용할 수 없는 가상환경을 $clueBackup 폴더에 보관했습니다."
    }
    Write-Host 'Python 3.12 가상환경을 만듭니다.'
    $clueBaseArgs = $clueBase.Arguments
    & $clueBase.Exe @clueBaseArgs -m venv .venv312
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 가상환경을 만들 수 없습니다. 설치 폴더 쓰기 권한과 디스크 여유 공간을 확인하세요.' }
}

function Invoke-CluePython {
    if ($FromLauncher) {
        # Windows PowerShell transcripts capture native output when it passes through the host.
        $ErrorActionPreference = 'Continue'
        & $cluePython @args 2>&1 | ForEach-Object { Write-Host $_ }
    } else {
        & $cluePython @args
    }
    if ($LASTEXITCODE -ne 0) { throw "CLUE Python 명령 실패 (exit $LASTEXITCODE). 위에 출력된 오류를 확인하세요." }
}

if ($PaddleWheel) {
    if ($CpuOnly) { throw '-CpuOnly와 -PaddleWheel은 함께 사용할 수 없습니다.' }
    $PaddleWheel = (Resolve-Path -LiteralPath $PaddleWheel).ProviderPath
}
$clueInstallLock = $null
$clueTranscribing = $false
Push-Location -LiteralPath $clueRoot
try {
    $clueCache = (New-Item -ItemType Directory -Force .cache).FullName
    try {
        $clueInstallLock = [IO.File]::Open((Join-Path $clueCache 'setup.lock'), 'OpenOrCreate', 'Write', 'None')
    } catch [System.IO.IOException] {
        throw "설치를 시작할 수 없습니다. 이미 열린 CLUE 설치를 마친 뒤 다시 실행하세요. $_"
    }
    if ($FromLauncher) {
        $clueLaunchLog = Join-Path $clueRoot 'clue-launch.log'
        if ($LogPath) { $clueLaunchLog = $LogPath }
        $clueLogText = ''
        if (Test-Path -LiteralPath $clueLaunchLog) {
            $clueLogText = [IO.File]::ReadAllText($clueLaunchLog, [Text.Encoding]::Default)
        }
        # Windows PowerShell chooses the transcript encoding from the existing BOM.
        [IO.File]::WriteAllText($clueLaunchLog, $clueLogText, [Text.UTF8Encoding]::new($true))
        Start-Transcript -LiteralPath $clueLaunchLog -Append | Out-Null
        $clueTranscribing = $true
        if (-not $EvaluationRuntime) { $Host.UI.RawUI.WindowTitle = 'CLUE 설치' }
        [Console]::OutputEncoding = [Text.Encoding]::UTF8
        $env:PYTHONIOENCODING = 'utf-8'
        $env:PYTHONUNBUFFERED = '1'
        Write-Host '선택한 CLUE 환경을 준비합니다.'
    }
    Initialize-ClueVenv

    if ($EvaluationCommon) {
        Write-Host '평가 런처, 오프라인 채점 및 분석에 필요한 패키지를 준비합니다.'
        $cluePipReady = & $cluePython -m scripts.evaluation_environment common
        if ($LASTEXITCODE -ne 0 -or -not ($cluePipReady | ConvertFrom-Json).pip_ready) {
            Invoke-CluePython -m ensurepip --upgrade
        }
        Invoke-CluePython -m pip install --disable-pip-version-check -r requirements-evaluation-common-win-py312.txt
        if ($RepairQt) {
            $clueQtPackages = & $cluePython -c "from importlib.metadata import version; names = ('PySide6', 'PySide6_Essentials', 'PySide6_Addons', 'shiboken6'); print('\n'.join(f'{name}=={version(name)}' for name in names))"
            if ($LASTEXITCODE -ne 0) { throw '설치된 PySide6 구성 버전을 확인하지 못했습니다.' }
            Invoke-CluePython -m pip install --disable-pip-version-check --force-reinstall --no-deps @clueQtPackages
        }
        Write-Host '공통 환경 설치를 완료했습니다.'
        return
    }

    $clueGpu = [bool]$PaddleWheel
    if (-not $CpuOnly -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $clueNvidiaList = & nvidia-smi --list-gpus 2>$null
        $clueGpu = $clueGpu -or ($LASTEXITCODE -eq 0 -and $clueNvidiaList -match '^GPU ')
    }
    if (-not $CpuOnly -and -not $clueGpu) {
        throw 'CLUE 서비스에는 CUDA 12.9 호환 NVIDIA GPU와 드라이버가 필요합니다. 드라이버 설치 후 다시 실행하세요.'
    }
    if (-not $ModelsOnly) {
        Write-Host 'Python 패키지를 준비합니다.'
        if (-not $EvaluationRuntime) { Invoke-CluePython -m pip install --upgrade pip }
        Invoke-CluePython -m pip install --disable-pip-version-check 'torch==2.14.1+cpu' --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
        Invoke-CluePython -m pip install -r requirements-integration-cpu-win-py312.txt

        if ($clueGpu) {
            Write-Host 'GPU 패키지를 준비합니다.'
            try {
                $cluePaddle = $PaddleWheel
                $cluePaddleReady = $false
                if ($EvaluationRuntime -and -not $cluePaddle) {
                    & $cluePython -m scripts.evaluation_environment paddle
                    $cluePaddleReady = $LASTEXITCODE -eq 0
                }
                if (-not $cluePaddleReady -and -not $cluePaddle) {
                    $clueWheelName = 'paddlepaddle_gpu-3.3.1-cp312-cp312-win_amd64.whl'
                    $clueWheelCache = (New-Item -ItemType Directory -Force .cache/wheels).FullName
                    $cluePaddle = Join-Path $clueWheelCache $clueWheelName
                    if (-not (Test-Path -LiteralPath $cluePaddle -PathType Leaf)) {
                        $clueUrl = "https://paddle-whl.cdn.bcebos.com/stable/cu129/paddlepaddle-gpu/$clueWheelName"
                        Write-Host 'Paddle CUDA 12.9 휠을 다운로드합니다 (약 810 MB).'
                        & curl.exe --progress-bar --show-error --fail --location --connect-timeout 15 `
                            --max-time 1800 --speed-time 45 --speed-limit 4096 --retry 2 `
                            --output "$cluePaddle.part" $clueUrl
                        if ($LASTEXITCODE -ne 0) { throw 'Paddle CUDA 휠 다운로드가 완료되지 않았습니다.' }
                        Move-Item -LiteralPath "$cluePaddle.part" -Destination $cluePaddle
                    }
                }
                if (-not $cluePaddleReady) {
                    Invoke-CluePython -m pip install --timeout 25 --retries 2 -c constraints-win-py312.txt $cluePaddle
                }
                Invoke-CluePython -m pip install -r requirements-integration-win-py312.txt
                Invoke-CluePython -c "from importlib.metadata import requires; assert 'nvidia-cudnn-cu12==9.9.0.52' in requires('paddlepaddle-gpu'), 'Paddle cu129 wheel required'"
            } catch {
                throw "GPU 패키지를 준비하지 못했습니다. NVIDIA 드라이버와 설치 로그를 확인하세요. $_"
            }
        }
        Invoke-CluePython -m pip check
    }

    if (-not $SkipModels -and -not $EvaluationRuntime) {
        Write-Host '모델 파일을 준비합니다.'
        $clueModelArgs = @()
        if ($clueGpu) { $clueModelArgs += '--gpu' }
        Invoke-CluePython -m scripts.prepare_demo_models @clueModelArgs
    }
    Write-Host 'CLUE 설치를 완료했습니다.'
} catch {
    if ($FromLauncher) {
        Write-Host "CLUE 설치 실패: $_" -ForegroundColor Red
        Write-Host '오류가 표시된 단계의 Python, NVIDIA 드라이버, 인터넷 연결 또는 저장 공간을 확인한 뒤 다시 실행하세요.'
        exit 1
    }
    throw
} finally {
    if ($clueTranscribing) { Stop-Transcript | Out-Null }
    if ($clueInstallLock) { $clueInstallLock.Dispose() }
    Pop-Location
}
