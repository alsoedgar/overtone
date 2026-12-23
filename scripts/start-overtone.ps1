[CmdletBinding(PositionalBinding = $false)]
param(
    [int]$Port = 0,
    [switch]$NoOpen,
    [switch]$SkipTools,
    [switch]$Offline,
    [switch]$WithCaptions,
    [switch]$WithOnnx,
    [ValidateSet('auto', 'cpu')]
    [string]$Device,
    [switch]$BuildFromSource,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

# Ensure TLS 1.2 on Windows PowerShell 5.1.
[Net.ServicePointManager]::SecurityProtocol = `
    [Net.ServicePointManager]::SecurityProtocol -bor `
    [Net.SecurityProtocolType]::Tls12

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir '..')
$ToolsDir = Join-Path $RepoRoot 'tools'
$FfmpegToolDir = Join-Path $ToolsDir 'ffmpeg\bin'
$VenvDir = Join-Path $RepoRoot '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'

function Write-Step {
    param([string]$Message)
    Write-Host "[overtone] $Message" -ForegroundColor Cyan
}

function Write-WarnMsg {
    param([string]$Message)
    Write-Host "[overtone] Warning: $Message" -ForegroundColor Yellow
}

function Test-CommandExists {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    return ($null -ne $cmd)
}

function Find-ExistingTool {
    param(
        [string]$ToolName,
        [string[]]$ExtraCandidates
    )
    foreach ($cand in $ExtraCandidates) {
        if ($cand -and (Test-Path -LiteralPath $cand -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $cand).Path
        }
    }
    $cmd = Get-Command ($ToolName + '.exe') -ErrorAction SilentlyContinue
    if ($null -ne $cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source)) {
        return $cmd.Source
    }
    return $null
}

function Find-WinGetPackageExe {
    param(
        [string]$PackagePrefix,
        [string]$RelativeGlob
    )
    if (-not $env:LOCALAPPDATA) { return $null }
    $pkgRoot = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
    if (-not (Test-Path -LiteralPath $pkgRoot -PathType Container)) { return $null }
    $dirs = Get-ChildItem -LiteralPath $pkgRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like "$PackagePrefix*" } |
        Sort-Object Name -Descending
    foreach ($d in $dirs) {
        $hits = Get-ChildItem -Path (Join-Path $d.FullName $RelativeGlob) `
            -File -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        if ($hits -and $hits.Count -gt 0) {
            return $hits[0].FullName
        }
    }
    return $null
}

function Find-VenvImageioFfmpeg {
    $binDir = Join-Path $VenvDir 'Lib\site-packages\imageio_ffmpeg\binaries'
    if (-not (Test-Path -LiteralPath $binDir -PathType Container)) { return $null }
    $hit = Get-ChildItem -LiteralPath $binDir -Filter 'ffmpeg-*.exe' -File `
        -ErrorAction SilentlyContinue | Sort-Object Name -Descending |
        Select-Object -First 1
    if ($hit) { return $hit.FullName }
    return $null
}

function Ensure-PortableYtdlp {
    $candidates = @(
        (Join-Path $ToolsDir 'yt-dlp.exe'),
        (Join-Path $VenvDir 'Scripts\yt-dlp.exe')
    )
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path $env:LOCALAPPDATA 'overtone\tools\yt-dlp.exe')
        $candidates += (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\yt-dlp.exe')
    }
    if ($env:USERPROFILE) {
        $candidates += (Join-Path $env:USERPROFILE 'scoop\shims\yt-dlp.exe')
        $candidates += (Join-Path $env:USERPROFILE 'scoop\apps\yt-dlp\current\yt-dlp.exe')
        $candidates += (Join-Path $env:USERPROFILE '.local\bin\yt-dlp.exe')
    }
    if ($env:ProgramData) {
        $candidates += (Join-Path $env:ProgramData 'chocolatey\bin\yt-dlp.exe')
    }
    $wg = Find-WinGetPackageExe -PackagePrefix 'yt-dlp.yt-dlp' -RelativeGlob 'yt-dlp.exe'
    if ($wg) { $candidates += $wg }

    $found = Find-ExistingTool -ToolName 'yt-dlp' -ExtraCandidates $candidates
    if ($found) {
        Write-Step "yt-dlp found: $found"
        return $found
    }

    if ($SkipTools -or $Offline) {
        Write-WarnMsg "yt-dlp not found (skipping download)."
        return $null
    }

    $dest = Join-Path $ToolsDir 'yt-dlp.exe'
    $tmp = Join-Path $ToolsDir 'yt-dlp.exe.tmp'
    $url = 'https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe'
    Write-Step "Downloading portable yt-dlp to tools\yt-dlp.exe..."
    try {
        New-Item -ItemType Directory -Path $ToolsDir -Force | Out-Null
        Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing -TimeoutSec 120
        Move-Item -LiteralPath $tmp -Destination $dest -Force
        Write-Step "Installed yt-dlp: $dest"
        return $dest
    } catch {
        if (Test-Path -LiteralPath $tmp) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
        }
        Write-WarnMsg "Could not download yt-dlp ($($_.Exception.Message)). Continuing without it."
        return $null
    }
}

function Ensure-PortableFfmpeg {
    $candidates = @(
        (Join-Path $FfmpegToolDir 'ffmpeg.exe'),
        (Join-Path $ToolsDir 'ffmpeg.exe'),
        (Join-Path $VenvDir 'Scripts\ffmpeg.exe')
    )
    $imgFf = Find-VenvImageioFfmpeg
    if ($imgFf) { $candidates += $imgFf }
    if ($env:LOCALAPPDATA) {
        $candidates += (Join-Path $env:LOCALAPPDATA 'overtone\tools\ffmpeg\bin\ffmpeg.exe')
        $candidates += (Join-Path $env:LOCALAPPDATA 'overtone\tools\ffmpeg.exe')
        $candidates += (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links\ffmpeg.exe')
    }
    if ($env:USERPROFILE) {
        $candidates += (Join-Path $env:USERPROFILE 'scoop\shims\ffmpeg.exe')
        $candidates += (Join-Path $env:USERPROFILE 'scoop\apps\ffmpeg\current\bin\ffmpeg.exe')
    }
    if ($env:ProgramData) {
        $candidates += (Join-Path $env:ProgramData 'chocolatey\bin\ffmpeg.exe')
    }
    $candidates += 'C:\ffmpeg\bin\ffmpeg.exe'
    $candidates += 'C:\Program Files\ffmpeg\bin\ffmpeg.exe'
    $wg = Find-WinGetPackageExe -PackagePrefix 'Gyan.FFmpeg' -RelativeGlob '*\bin\ffmpeg.exe'
    if ($wg) { $candidates += $wg }

    $found = Find-ExistingTool -ToolName 'ffmpeg' -ExtraCandidates $candidates
    if ($found) {
        Write-Step "ffmpeg found: $found"
        return $found
    }

    if ($SkipTools -or $Offline) {
        Write-WarnMsg "ffmpeg not found (skipping download). WAV & browser-decoded uploads still work."
        return $null
    }

    $zipPath = Join-Path $ToolsDir 'ffmpeg-release-essentials.zip'
    $extractDir = Join-Path $ToolsDir '_ffmpeg_extract'
    $url = 'https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip'
    Write-Step "Downloading portable ffmpeg essentials to tools\ffmpeg\bin\..."
    try {
        New-Item -ItemType Directory -Path $ToolsDir -Force | Out-Null
        Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing -TimeoutSec 300
        if (Test-Path -LiteralPath $extractDir) {
            Remove-Item -LiteralPath $extractDir -Recurse -Force
        }
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
        $ffBin = Get-ChildItem -LiteralPath $extractDir -Recurse -Filter 'ffmpeg.exe' `
            -File | Select-Object -First 1
        if (-not $ffBin) {
            throw "ffmpeg.exe was not found inside the downloaded archive."
        }
        New-Item -ItemType Directory -Path $FfmpegToolDir -Force | Out-Null
        Copy-Item -LiteralPath $ffBin.FullName -Destination (Join-Path $FfmpegToolDir 'ffmpeg.exe') -Force
        $fpBin = Join-Path $ffBin.DirectoryName 'ffprobe.exe'
        if (Test-Path -LiteralPath $fpBin -PathType Leaf) {
            Copy-Item -LiteralPath $fpBin -Destination (Join-Path $FfmpegToolDir 'ffprobe.exe') -Force
        }
        $dest = Join-Path $FfmpegToolDir 'ffmpeg.exe'
        Write-Step "Installed ffmpeg: $dest"
        return $dest
    } catch {
        Write-WarnMsg "Could not download ffmpeg ($($_.Exception.Message)). WAV & browser-decoded uploads still work."
        return $null
    } finally {
        if (Test-Path -LiteralPath $zipPath) {
            Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $extractDir) {
            Remove-Item -LiteralPath $extractDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Find-NewestOvertoneExe {
    $candidates = @(
        (Join-Path $RepoRoot 'build-studio\cli\Release\overtone.exe'),
        (Join-Path $RepoRoot 'build-msvc\cli\Release\overtone.exe'),
        (Join-Path $RepoRoot 'build-portable\cli\Release\overtone.exe'),
        (Join-Path $RepoRoot 'build\cli\Release\overtone.exe'),
        (Join-Path $RepoRoot 'build\cli\overtone.exe'),
        (Join-Path $ToolsDir 'bin\overtone.exe'),
        (Join-Path $RepoRoot 'overtone.exe')
    )
    $existing = @()
    foreach ($p in $candidates) {
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            $existing += Get-Item -LiteralPath $p
        }
    }
    if ($existing.Count -eq 0) { return $null }
    $newest = $existing | Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    return $newest.FullName
}

function Build-OvertoneFromSource {
    if (-not (Test-CommandExists 'cmake')) {
        Write-WarnMsg "CMake not found on PATH; cannot build overtone.exe automatically."
        return $null
    }
    $buildDir = Join-Path $RepoRoot 'build-studio'
    Write-Step "Building overtone.exe in build-studio\ (Release)..."
    $hasNinja = Test-CommandExists 'ninja'
    $hasGxx = Test-CommandExists 'g++'
    if (Test-Path -LiteralPath (Join-Path $buildDir 'CMakeCache.txt')) {
        cmake --build $buildDir --config Release --target overtone
    } elseif ($hasNinja -and $hasGxx) {
        cmake -S $RepoRoot -B $buildDir -G 'Ninja' -DCMAKE_BUILD_TYPE=Release
        if ($LASTEXITCODE -ne 0) { return $null }
        cmake --build $buildDir --target overtone
    } else {
        cmake -S $RepoRoot -B $buildDir -A x64
        if ($LASTEXITCODE -ne 0) { return $null }
        cmake --build $buildDir --config Release --target overtone
    }
    if ($LASTEXITCODE -ne 0) {
        Write-WarnMsg "CMake build failed."
        return $null
    }
    return Find-NewestOvertoneExe
}

function Ensure-WebDist {
    $distIndex = Join-Path $RepoRoot 'web\dist\index.html'
    if (Test-Path -LiteralPath $distIndex -PathType Leaf) {
        return
    }
    $webDir = Join-Path $RepoRoot 'web'
    if (-not (Test-Path -LiteralPath (Join-Path $webDir 'package.json') -PathType Leaf)) {
        return
    }
    if (-not (Test-CommandExists 'npm')) {
        Write-WarnMsg "npm not found; starting with the embedded web UI."
        return
    }
    $nodeModules = Join-Path $webDir 'node_modules'
    if (-not (Test-Path -LiteralPath $nodeModules -PathType Container)) {
        if ($Offline) {
            Write-WarnMsg "web\dist and web\node_modules missing in offline mode; using embedded UI."
            return
        }
        Write-Step "Installing web UI dependencies (npm --prefix web ci)..."
        npm --prefix $webDir ci
        if ($LASTEXITCODE -ne 0) {
            Write-WarnMsg "npm ci failed; using embedded UI."
            return
        }
    }
    Write-Step "Building web UI (npm --prefix web run build)..."
    npm --prefix $webDir run build
    if ($LASTEXITCODE -ne 0) {
        Write-WarnMsg "Web UI build failed; using embedded UI."
    }
}

function Ensure-CaptionsEnv {
    if (-not $WithCaptions) { return }
    if ($Offline) {
        Write-WarnMsg "-WithCaptions skipped in -Offline mode."
        return
    }
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        Write-Step "Creating Python virtual environment (.venv) for captions..."
        if (Test-CommandExists 'py') {
            py -3.11 -m venv $VenvDir
            if ($LASTEXITCODE -ne 0) {
                py -3 -m venv $VenvDir
            }
        } elseif (Test-CommandExists 'python') {
            python -m venv $VenvDir
        } else {
            Write-WarnMsg "Python not found; skipping caption setup."
            return
        }
    }
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        Write-WarnMsg "Could not create .venv; skipping caption setup."
        return
    }
    Write-Step "Installing faster-whisper==1.2.1 into .venv..."
    & $VenvPython -m pip install 'faster-whisper==1.2.1'
    if ($LASTEXITCODE -ne 0) {
        Write-WarnMsg "Failed to install faster-whisper."
        return
    }
    Write-Step "Caching tiny.en Whisper model..."
    & $VenvPython -c "from faster_whisper import WhisperModel; WhisperModel('tiny.en', device='cpu', compute_type='int8')"
}

function Ensure-OnnxEnv {
    if (-not $WithOnnx) { return }
    if ($Offline) {
        Write-WarnMsg "-WithOnnx skipped in -Offline mode."
        return
    }
    $setupScript = Join-Path $ScriptDir 'setup-onnx.ps1'
    if (-not (Test-Path -LiteralPath $setupScript -PathType Leaf)) {
        Write-WarnMsg "scripts\setup-onnx.ps1 not found; skipping ONNX setup."
        return
    }
    $onnxArgs = @()
    if ($BuildFromSource) {
        $onnxArgs += '-SkipBuild'
    }
    Write-Step "Running scripts\setup-onnx.ps1..."
    & $setupScript @onnxArgs
    if ($LASTEXITCODE -ne 0) {
        Write-WarnMsg "ONNX Runtime setup failed (exit code $LASTEXITCODE). Continuing without failing launch."
    }
}

Push-Location $RepoRoot
$previousDevice = $env:OVERTONE_ONNX_DEVICE
try {
    if ($Device) {
        $normalizedDevice = $Device.ToLowerInvariant()
        $env:OVERTONE_ONNX_DEVICE = $normalizedDevice
        if ($normalizedDevice -eq 'cpu') {
            Write-Step "Inference device: CPU (forced via -Device)"
        } else {
            Write-Step "Inference device: auto (GPU/CPU detection via -Device)"
        }
    } elseif (-not [string]::IsNullOrWhiteSpace($env:OVERTONE_ONNX_DEVICE)) {
        $existingDevice = $env:OVERTONE_ONNX_DEVICE.Trim().ToLowerInvariant()
        if ($existingDevice -eq 'cpu') {
            Write-Step "Inference device: CPU (forced via OVERTONE_ONNX_DEVICE)"
        } elseif ($existingDevice -eq 'auto') {
            Write-Step "Inference device: auto (GPU/CPU detection via OVERTONE_ONNX_DEVICE)"
        } else {
            Write-Step "Inference device: $($env:OVERTONE_ONNX_DEVICE) (from OVERTONE_ONNX_DEVICE)"
        }
    } else {
        Write-Step "Inference device: auto (default GPU/CPU detection)"
    }
    Ensure-OnnxEnv
    $exe = $null
    if ($BuildFromSource) {
        $exe = Build-OvertoneFromSource
    }
    if (-not $exe) {
        $exe = Find-NewestOvertoneExe
    }
    if (-not $exe -and -not $Offline) {
        $exe = Build-OvertoneFromSource
    }
    if (-not $exe) {
        Write-Host ""
        Write-Host "ERROR: No overtone.exe binary found." -ForegroundColor Red
        Write-Host "Build it first with:"
        Write-Host "  cmake --preset msvc-release; cmake --build --preset msvc-release"
        Write-Host "or install CMake + Visual Studio Build Tools / MinGW and re-run."
        exit 1
    }

    Ensure-WebDist
    $ytdlp = Ensure-PortableYtdlp
    $ffmpeg = Ensure-PortableFfmpeg
    Ensure-CaptionsEnv

    $serveArgs = @('serve')
    if ($Port -gt 0) {
        $serveArgs += '--port'
        $serveArgs += "$Port"
    }
    if ($NoOpen) {
        $serveArgs += '--no-open'
    }
    if ($ytdlp) {
        $serveArgs += '--ytdlp-path'
        $serveArgs += $ytdlp
    }
    if ($ffmpeg) {
        $serveArgs += '--ffmpeg-path'
        $serveArgs += $ffmpeg
    }
    if ($ExtraArgs) {
        $serveArgs += $ExtraArgs
    }

    Write-Step "Launching $exe $($serveArgs -join ' ')"
    & $exe @serveArgs
    exit $LASTEXITCODE
} finally {
    if ([string]::IsNullOrEmpty($previousDevice)) {
        $env:OVERTONE_ONNX_DEVICE = $null
    } else {
        $env:OVERTONE_ONNX_DEVICE = $previousDevice
    }
    Pop-Location
}
