[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet('auto', 'cuda', 'dml')]
    [string]$Provider = 'auto',
    [string]$Version = '1.24.4',
    [string]$DirectMLVersion = '',
    [string]$BuildDir = '',
    [switch]$SkipModels,
    [switch]$SkipBuild,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

# Ensure TLS 1.2 on Windows PowerShell 5.1.
[Net.ServicePointManager]::SecurityProtocol = `
    [Net.ServicePointManager]::SecurityProtocol -bor `
    [Net.SecurityProtocolType]::Tls12

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir '..')).Path
$OrtRoot = Join-Path $RepoRoot 'tools\onnxruntime'
$OrtInclude = Join-Path $OrtRoot 'include'
$OrtLib = Join-Path $OrtRoot 'lib'
$OrtCudaRoot = Join-Path $RepoRoot 'tools\onnxruntime-cuda'
$OrtCudaInclude = Join-Path $OrtCudaRoot 'include'
$OrtCudaLib = Join-Path $OrtCudaRoot 'lib'
$CudaOrtVersion = '1.32.0'
$CudaOrtUrl = "https://github.com/microsoft/onnxruntime/releases/download/v$CudaOrtVersion/onnxruntime-win-x64-gpu_cuda13-$CudaOrtVersion.zip"
$ModelsDir = Join-Path $RepoRoot 'models\onnx'
$VenvPython = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$FetchScript = Join-Path $RepoRoot 'ml\training\fetch_pretrained_onnx.py'

function Write-Step {
    param([string]$Message)
    Write-Host "[overtone-onnx] $Message" -ForegroundColor Cyan
}

function Write-WarnMsg {
    param([string]$Message)
    Write-Host "[overtone-onnx] Warning: $Message" -ForegroundColor Yellow
}

function Test-CommandExists {
    param([string]$Name)
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    return ($null -ne $cmd)
}

function Test-NvidiaCudaReady {
    try {
        $nvidiaSmi = $null
        if ($env:SystemRoot) {
            $sys32Path = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
            if (Test-Path -LiteralPath $sys32Path -PathType Leaf) {
                $nvidiaSmi = $sys32Path
            }
        }
        if (-not $nvidiaSmi) {
            $cmd = Get-Command 'nvidia-smi' -ErrorAction SilentlyContinue
            if ($cmd) { $nvidiaSmi = $cmd.Source }
        }
        if (-not $nvidiaSmi) {
            return $false
        }

        $output = & $nvidiaSmi 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $output) {
            return $false
        }
        $header = ($output | Select-Object -First 6) -join "`n"
        # Newer drivers (e.g. 610.x) report "CUDA UMD Version: 13.3", older ones report "CUDA Version: 13.0".
        if ($header -match 'CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)') {
            $major = [int]$Matches[1]
            return ($major -ge 13)
        }
        return $false
    } catch {
        return $false
    }
}

function Expand-OrtCudaZipSkipPdb {
    param(
        [string]$ZipPath,
        [string]$DestinationDir
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $destFull = [System.IO.Path]::GetFullPath($DestinationDir)
    if (-not $destFull.EndsWith([System.IO.Path]::DirectorySeparatorChar)) {
        $destFull += [System.IO.Path]::DirectorySeparatorChar
    }
    New-Item -ItemType Directory -Path $DestinationDir -Force | Out-Null

    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $archive.Entries) {
            if ([string]::IsNullOrEmpty($entry.Name)) { continue }
            if ($entry.FullName.EndsWith('.pdb', [StringComparison]::OrdinalIgnoreCase)) { continue }

            $normalized = $entry.FullName -replace '\\', '/'
            $slashIdx = $normalized.IndexOf('/')
            if ($slashIdx -lt 0) {
                $relPath = $normalized
            } else {
                $relPath = $normalized.Substring($slashIdx + 1)
            }
            if ([string]::IsNullOrEmpty($relPath)) { continue }

            $targetPath = [System.IO.Path]::GetFullPath((Join-Path $DestinationDir ($relPath -replace '/', '\')))
            if (-not $targetPath.StartsWith($destFull, [StringComparison]::OrdinalIgnoreCase)) {
                throw "Refusing to extract zip entry outside destination directory: $($entry.FullName)"
            }
            $parentDir = Split-Path -Parent $targetPath
            if ($parentDir -and -not (Test-Path -LiteralPath $parentDir -PathType Container)) {
                New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
            }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $targetPath, $true)
        }
    } finally {
        if ($archive) { $archive.Dispose() }
    }
}

function Expand-WheelDlls {
    param(
        [string]$WheelPath,
        [string]$DestinationLibDir
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    New-Item -ItemType Directory -Path $DestinationLibDir -Force | Out-Null
    $extracted = 0
    $archive = [System.IO.Compression.ZipFile]::OpenRead($WheelPath)
    try {
        foreach ($entry in $archive.Entries) {
            if ([string]::IsNullOrEmpty($entry.Name)) { continue }
            if (-not $entry.Name.EndsWith('.dll', [StringComparison]::OrdinalIgnoreCase)) { continue }
            $targetPath = Join-Path $DestinationLibDir $entry.Name
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $targetPath, $true)
            $extracted++
        }
    } finally {
        if ($archive) { $archive.Dispose() }
    }
    return $extracted
}

function Install-OnnxRuntimeCuda13 {
    $required = @(
        (Join-Path $OrtCudaInclude 'onnxruntime_cxx_api.h'),
        (Join-Path $OrtCudaLib 'onnxruntime.lib'),
        (Join-Path $OrtCudaLib 'onnxruntime.dll'),
        (Join-Path $OrtCudaLib 'onnxruntime_providers_cuda.dll'),
        (Join-Path $OrtCudaLib 'cublas64_13.dll'),
        (Join-Path $OrtCudaLib 'cudnn64_9.dll')
    )
    $allPresent = $true
    foreach ($p in $required) {
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            $allPresent = $false
            break
        }
    }
    if ($allPresent -and -not $Force) {
        Write-Step "ONNX Runtime CUDA 13 SDK already present at tools\onnxruntime-cuda\ (use -Force to reinstall)."
        return
    }

    # CRITICAL: nvidia-cudnn-cu13 MUST be pinned to 9.24.0.43; 9.29.0.40 hangs indefinitely
    # inside cudnnBackendExecuteInternal (engine_id: 1) on HTDemucs's 4098x1x4096x1 ConvTranspose.
    $cudaWheelSpecs = @(
        'nvidia-cuda-runtime',
        'nvidia-cublas',
        'nvidia-cudnn-cu13==9.24.0.43',
        'nvidia-cufft',
        'nvidia-cuda-nvrtc',
        'nvidia-nvjitlink'
    )

    $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("overtone_ort_cuda_" + [Guid]::NewGuid().ToString('N'))
    $ortZip = Join-Path $tmpRoot "onnxruntime-win-x64-gpu_cuda13-$CudaOrtVersion.zip"

    try {
        New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
        Write-Step "Downloading ONNX Runtime CUDA 13 $CudaOrtVersion..."
        Invoke-WebRequest -Uri $CudaOrtUrl -OutFile $ortZip -UseBasicParsing -TimeoutSec 600

        Write-Step "Extracting ONNX Runtime CUDA 13 SDK (skipping .pdb symbols)..."
        Expand-OrtCudaZipSkipPdb -ZipPath $ortZip -DestinationDir $OrtCudaRoot

        foreach ($spec in $cudaWheelSpecs) {
            $parts = $spec -split '=='
            $pkgName = $parts[0]
            $pkgVer = if ($parts.Count -ge 2) { $parts[1] } else { '' }
            $metaUrl = if ($pkgVer) {
                "https://pypi.org/pypi/$pkgName/$pkgVer/json"
            } else {
                "https://pypi.org/pypi/$pkgName/json"
            }
            Write-Step "Resolving PyPI Windows wheel for $spec..."
            $meta = Invoke-RestMethod -Uri $metaUrl -UseBasicParsing -TimeoutSec 60
            $wheel = $meta.urls |
                Where-Object { $_.packagetype -eq 'bdist_wheel' -and $_.filename -match 'win_amd64\.whl$' } |
                Select-Object -First 1
            if (-not $wheel) {
                throw "No win_amd64 wheel found on PyPI for $spec"
            }
            $whlPath = Join-Path $tmpRoot $wheel.filename
            Write-Step "Downloading $($wheel.filename)..."
            Invoke-WebRequest -Uri $wheel.url -OutFile $whlPath -UseBasicParsing -TimeoutSec 600
            $count = Expand-WheelDlls -WheelPath $whlPath -DestinationLibDir $OrtCudaLib
            Write-Step "Extracted $count DLL(s) from $($wheel.filename) into tools\onnxruntime-cuda\lib\"
        }

        foreach ($p in $required) {
            if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
                throw "Missing expected ONNX Runtime CUDA 13 file after extraction: $p"
            }
        }
        Write-Step "Installed ONNX Runtime CUDA 13 SDK into tools\onnxruntime-cuda\"
    } finally {
        if (Test-Path -LiteralPath $tmpRoot) {
            Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Get-NuGetDirectMLVersion {
    param([string]$ExtractDir)
    if ($DirectMLVersion -and $DirectMLVersion.Trim() -ne '') {
        return $DirectMLVersion.Trim()
    }
    $nuspecFile = Get-ChildItem -LiteralPath $ExtractDir -Filter '*.nuspec' -File `
        -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($nuspecFile) {
        try {
            [xml]$xml = Get-Content -LiteralPath $nuspecFile.FullName -Raw
            $deps = $xml.SelectNodes("//*[local-name()='dependency' and @id='Microsoft.AI.DirectML']")
            if ($deps -and $deps.Count -gt 0) {
                $rawVer = [string]$deps[0].GetAttribute('version')
                if ($rawVer) {
                    $cleaned = $rawVer.Trim().TrimStart('[', '(').Split(',')[0].Trim()
                    if ($cleaned) { return $cleaned }
                }
            }
        } catch {
            Write-WarnMsg "Could not parse DirectML dependency version from nuspec ($($_.Exception.Message))."
        }
    }
    return '1.15.4'
}

function Install-OnnxRuntimeDirectML {
    $required = @(
        (Join-Path $OrtInclude 'onnxruntime_cxx_api.h'),
        (Join-Path $OrtLib 'onnxruntime.lib'),
        (Join-Path $OrtLib 'onnxruntime.dll'),
        (Join-Path $OrtLib 'DirectML.dll')
    )
    $allPresent = $true
    foreach ($p in $required) {
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            $allPresent = $false
            break
        }
    }
    if ($allPresent -and -not $Force) {
        Write-Step "ONNX Runtime DirectML SDK already present at tools\onnxruntime\ (use -Force to reinstall)."
        return
    }

    $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("overtone_ort_" + [Guid]::NewGuid().ToString('N'))
    $ortZip = Join-Path $tmpRoot 'onnxruntime-directml.zip'
    $ortExtract = Join-Path $tmpRoot 'ort_pkg'
    $dmlZip = Join-Path $tmpRoot 'directml.zip'
    $dmlExtract = Join-Path $tmpRoot 'dml_pkg'

    try {
        New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null
        $verLower = $Version.Trim().ToLowerInvariant()
        $ortUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/$verLower/microsoft.ml.onnxruntime.directml.$verLower.nupkg"
        Write-Step "Downloading Microsoft.ML.OnnxRuntime.DirectML $Version..."
        Invoke-WebRequest -Uri $ortUrl -OutFile $ortZip -UseBasicParsing -TimeoutSec 300

        Expand-Archive -LiteralPath $ortZip -DestinationPath $ortExtract -Force

        $pkgInclude = Join-Path $ortExtract 'build\native\include'
        $pkgNative = Join-Path $ortExtract 'runtimes\win-x64\native'
        if (-not (Test-Path -LiteralPath $pkgInclude -PathType Container)) {
            throw "Expected headers directory not found in package: build\native\include"
        }
        if (-not (Test-Path -LiteralPath $pkgNative -PathType Container)) {
            throw "Expected native binaries directory not found in package: runtimes\win-x64\native"
        }

        New-Item -ItemType Directory -Path $OrtInclude -Force | Out-Null
        New-Item -ItemType Directory -Path $OrtLib -Force | Out-Null

        Copy-Item -Path (Join-Path $pkgInclude '*') -Destination $OrtInclude -Recurse -Force

        foreach ($name in @('onnxruntime.lib', 'onnxruntime.dll', 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll')) {
            $src = Join-Path $pkgNative $name
            if (Test-Path -LiteralPath $src -PathType Leaf) {
                Copy-Item -LiteralPath $src -Destination (Join-Path $OrtLib $name) -Force
            }
        }

        # DirectML.dll may be bundled in the package or pulled via Microsoft.AI.DirectML dependency.
        $bundledDml = Join-Path $pkgNative 'DirectML.dll'
        if (Test-Path -LiteralPath $bundledDml -PathType Leaf) {
            Copy-Item -LiteralPath $bundledDml -Destination (Join-Path $OrtLib 'DirectML.dll') -Force
        } else {
            $dmlVer = Get-NuGetDirectMLVersion -ExtractDir $ortExtract
            $dmlVerLower = $dmlVer.ToLowerInvariant()
            $dmlUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/$dmlVerLower/microsoft.ai.directml.$dmlVerLower.nupkg"
            Write-Step "Downloading Microsoft.AI.DirectML $dmlVer..."
            Invoke-WebRequest -Uri $dmlUrl -OutFile $dmlZip -UseBasicParsing -TimeoutSec 300
            Expand-Archive -LiteralPath $dmlZip -DestinationPath $dmlExtract -Force

            $dmlDll = Join-Path $dmlExtract 'bin\x64-win\DirectML.dll'
            if (-not (Test-Path -LiteralPath $dmlDll -PathType Leaf)) {
                $hit = Get-ChildItem -LiteralPath $dmlExtract -Recurse -Filter 'DirectML.dll' -File `
                    -ErrorAction SilentlyContinue |
                    Where-Object { $_.FullName -match 'x64' } |
                    Select-Object -First 1
                if ($hit) { $dmlDll = $hit.FullName }
            }
            if (-not (Test-Path -LiteralPath $dmlDll -PathType Leaf)) {
                throw "DirectML.dll (x64) was not found inside Microsoft.AI.DirectML $dmlVer package."
            }
            Copy-Item -LiteralPath $dmlDll -Destination (Join-Path $OrtLib 'DirectML.dll') -Force
        }

        foreach ($p in $required) {
            if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
                throw "Missing expected ONNX Runtime file after extraction: $p"
            }
        }
        Write-Step "Installed ONNX Runtime DirectML SDK into tools\onnxruntime\"
    } finally {
        if (Test-Path -LiteralPath $tmpRoot) {
            Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Invoke-FetchModel {
    param(
        [string]$PythonExe,
        [string[]]$PrefixArgs,
        [string]$ModelName
    )
    $pyArgs = @()
    if ($PrefixArgs) { $pyArgs += $PrefixArgs }
    $pyArgs += $FetchScript
    $pyArgs += '--model'
    $pyArgs += $ModelName
    $pyArgs += '--out-dir'
    $pyArgs += $ModelsDir
    if ($Force) { $pyArgs += '--force' }
    Write-Step "Fetching pretrained model '$ModelName'..."
    & $PythonExe @pyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to fetch model '$ModelName' (exit code $LASTEXITCODE)."
    }
}

function Install-PretrainedModels {
    if ($SkipModels) {
        Write-Step "Skipping pretrained model download (-SkipModels)."
        return
    }
    if (-not (Test-Path -LiteralPath $FetchScript -PathType Leaf)) {
        throw "Model fetch script not found: $FetchScript"
    }

    $pyExe = $null
    $pyPrefix = @()
    if (Test-Path -LiteralPath $VenvPython -PathType Leaf) {
        $pyExe = $VenvPython
    } elseif (Test-CommandExists 'py') {
        $pyExe = 'py'
        $pyPrefix = @('-3')
    } elseif (Test-CommandExists 'python') {
        $pyExe = 'python'
    } else {
        throw "Python not found. Install Python 3.10+ or create .venv before running setup-onnx.ps1."
    }

    New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
    Invoke-FetchModel -PythonExe $pyExe -PrefixArgs $pyPrefix -ModelName 'htdemucs_6s_conv'
    Invoke-FetchModel -PythonExe $pyExe -PrefixArgs $pyPrefix -ModelName 'basic_pitch'
    Write-Step "Pretrained ONNX models ready in models\onnx\"
}

function Invoke-OnnxRebuild {
    param(
        [string]$ProviderLabel = 'AUTO'
    )
    if ($SkipBuild) {
        Write-Step "Skipping CMake rebuild (-SkipBuild)."
        return
    }
    if (-not (Test-CommandExists 'cmake')) {
        Write-WarnMsg "cmake not found on PATH; skipping rebuild. Reconfigure with cmake to enable ONNX Runtime."
        return
    }

    $targetDir = $null
    if ($BuildDir -and $BuildDir.Trim() -ne '') {
        if ([System.IO.Path]::IsPathRooted($BuildDir)) {
            $targetDir = $BuildDir
        } else {
            $targetDir = Join-Path $RepoRoot $BuildDir
        }
    } elseif (Test-Path -LiteralPath (Join-Path $RepoRoot 'build-studio\CMakeCache.txt') -PathType Leaf) {
        $targetDir = Join-Path $RepoRoot 'build-studio'
    } elseif (Test-Path -LiteralPath (Join-Path $RepoRoot 'build\CMakeCache.txt') -PathType Leaf) {
        $targetDir = Join-Path $RepoRoot 'build'
    } else {
        $targetDir = Join-Path $RepoRoot 'build-studio'
    }

    Write-Step "Configuring and building overtone in $targetDir (Release)..."
    if (Test-Path -LiteralPath (Join-Path $targetDir 'CMakeCache.txt') -PathType Leaf) {
        cmake -S $RepoRoot -B $targetDir -DOVERTONE_USE_ONNXRUNTIME=AUTO
        if ($LASTEXITCODE -ne 0) { throw "CMake reconfigure failed." }
        cmake --build $targetDir --config Release --target overtone
    } elseif ((Test-CommandExists 'ninja') -and (Test-CommandExists 'g++')) {
        cmake -S $RepoRoot -B $targetDir -G 'Ninja' -DCMAKE_BUILD_TYPE=Release -DOVERTONE_USE_ONNXRUNTIME=AUTO
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }
        cmake --build $targetDir --target overtone
    } else {
        cmake -S $RepoRoot -B $targetDir -A x64 -DOVERTONE_USE_ONNXRUNTIME=AUTO
        if ($LASTEXITCODE -ne 0) { throw "CMake configure failed." }
        cmake --build $targetDir --config Release --target overtone
    }
    if ($LASTEXITCODE -ne 0) {
        throw "CMake build failed."
    }
    Write-Step "Build complete with ONNX Runtime [$ProviderLabel] DLLs copied alongside overtone.exe."
}

Push-Location $RepoRoot
try {
    $providerLabel = ''
    if ($Provider -eq 'cuda') {
        Install-OnnxRuntimeCuda13
        $providerLabel = 'CUDA 13 (tools\onnxruntime-cuda\)'
    } elseif ($Provider -eq 'dml') {
        Install-OnnxRuntimeDirectML
        $providerLabel = 'DirectML (tools\onnxruntime\)'
    } else {
        if (Test-NvidiaCudaReady) {
            try {
                Install-OnnxRuntimeCuda13
                $providerLabel = 'CUDA 13 (tools\onnxruntime-cuda\)'
            } catch {
                Write-WarnMsg "CUDA 13 ONNX Runtime installation failed ($($_.Exception.Message)); falling back to DirectML."
                Install-OnnxRuntimeDirectML
                $providerLabel = 'DirectML (tools\onnxruntime\)'
            }
        } else {
            Install-OnnxRuntimeDirectML
            $providerLabel = 'DirectML (tools\onnxruntime\)'
        }
    }
    Write-Step "Active ONNX Runtime SDK: $providerLabel"
    Install-PretrainedModels
    Invoke-OnnxRebuild -ProviderLabel $providerLabel
} finally {
    Pop-Location
}
