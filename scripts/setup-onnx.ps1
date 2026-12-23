[CmdletBinding(PositionalBinding = $false)]
param(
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
    Invoke-FetchModel -PythonExe $pyExe -PrefixArgs $pyPrefix -ModelName 'htdemucs_6s_fp16'
    Invoke-FetchModel -PythonExe $pyExe -PrefixArgs $pyPrefix -ModelName 'basic_pitch'
    Write-Step "Pretrained ONNX models ready in models\onnx\"
}

function Invoke-OnnxRebuild {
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
    Write-Step "Build complete with ONNX Runtime + DirectML DLLs copied alongside overtone.exe."
}

Push-Location $RepoRoot
try {
    Install-OnnxRuntimeDirectML
    Install-PretrainedModels
    Invoke-OnnxRebuild
} finally {
    Pop-Location
}
