"""Unit and regression tests for bootstrap.py and start-overtone.ps1 device handling."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import bootstrap  # noqa: E402

START_SCRIPT = REPO_ROOT / "scripts" / "start-overtone.ps1"
SETUP_ONNX_SCRIPT = REPO_ROOT / "scripts" / "setup-onnx.ps1"


class ResolveInferenceDeviceTest(unittest.TestCase):
    def test_cli_device_overrides_env_case_insensitively(self):
        self.assertEqual(
            bootstrap.resolve_inference_device("auto", {"OVERTONE_ONNX_DEVICE": "cpu"}),
            "auto",
        )
        self.assertEqual(
            bootstrap.resolve_inference_device("CPU", {"OVERTONE_ONNX_DEVICE": "auto"}),
            "cpu",
        )
        self.assertEqual(
            bootstrap.resolve_inference_device(" Auto ", {}),
            "auto",
        )

    def test_omitted_cli_preserves_env_or_returns_none(self):
        self.assertEqual(
            bootstrap.resolve_inference_device(None, {"OVERTONE_ONNX_DEVICE": "cpu"}),
            "cpu",
        )
        self.assertEqual(
            bootstrap.resolve_inference_device(None, {"OVERTONE_ONNX_DEVICE": " AUTO "}),
            "auto",
        )
        self.assertIsNone(bootstrap.resolve_inference_device(None, {}))
        self.assertIsNone(
            bootstrap.resolve_inference_device(None, {"OVERTONE_ONNX_DEVICE": "   "})
        )

    def test_invalid_cli_device_raises_value_error(self):
        with self.assertRaises(ValueError):
            bootstrap.resolve_inference_device("cuda", {})
        with self.assertRaises(ValueError):
            bootstrap.resolve_inference_device("", {})


class BootstrapMainDeviceTest(unittest.TestCase):
    def _run_main(self, argv, initial_env):
        fake_exe = Path(tempfile.gettempdir()) / "overtone_fake.exe"
        observed = {}

        def fake_call(cmd):
            observed["cmd"] = list(cmd)
            observed["env_device"] = os.environ.get("OVERTONE_ONNX_DEVICE")
            return 0

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch.dict(os.environ, initial_env, clear=True),
            patch.object(bootstrap, "is_windows", return_value=True),
            patch.object(bootstrap, "find_newest_overtone", return_value=fake_exe),
            patch.object(bootstrap, "ensure_web_dist"),
            patch.object(bootstrap, "ensure_ytdlp", return_value=None),
            patch.object(bootstrap, "ensure_ffmpeg", return_value=None),
            patch.object(bootstrap, "ensure_captions"),
            patch.object(bootstrap, "ensure_onnx", return_value=False),
            patch.object(bootstrap.subprocess, "call", side_effect=fake_call) as call_mock,
            patch.object(os, "chdir"),
            redirect_stdout(stdout_buf),
            redirect_stderr(stderr_buf),
        ):
            rc = bootstrap.main(argv)
        return rc, observed, call_mock, stdout_buf.getvalue(), stderr_buf.getvalue(), fake_exe

    def test_inference_device_cpu_sets_env_and_logs(self):
        rc, observed, call_mock, out, _err, fake_exe = self._run_main(
            ["--inference-device", "cpu", "--offline", "--skip-tools", "--no-open"],
            {},
        )
        self.assertEqual(rc, 0)
        call_mock.assert_called_once()
        self.assertEqual(observed["env_device"], "cpu")
        self.assertEqual(observed["cmd"], [str(fake_exe), "serve", "--no-open"])
        self.assertIn("CPU", out)

    def test_inference_device_cpu_mixed_case_accepted(self):
        rc, observed, _call_mock, out, _err, _fake_exe = self._run_main(
            ["--inference-device", "CpU", "--offline", "--skip-tools", "--no-open"],
            {},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(observed["env_device"], "cpu")
        self.assertIn("CPU", out)

    def test_inference_device_auto_overrides_existing_cpu_env(self):
        rc, observed, _call_mock, out, _err, _fake_exe = self._run_main(
            ["--inference-device", "auto", "--offline", "--skip-tools", "--no-open"],
            {"OVERTONE_ONNX_DEVICE": "cpu"},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(observed["env_device"], "auto")
        self.assertIn("auto (GPU/CPU detection", out)

    def test_omitting_inference_device_preserves_existing_env(self):
        rc, observed, _call_mock, out, _err, _fake_exe = self._run_main(
            ["--offline", "--skip-tools", "--no-open"],
            {"OVERTONE_ONNX_DEVICE": "cpu"},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(observed["env_device"], "cpu")
        self.assertIn("CPU (forced via OVERTONE_ONNX_DEVICE)", out)

    def test_omitting_inference_device_leaves_unset_env_absent(self):
        rc, observed, _call_mock, out, _err, _fake_exe = self._run_main(
            ["--offline", "--skip-tools", "--no-open"],
            {},
        )
        self.assertEqual(rc, 0)
        self.assertIsNone(observed["env_device"])
        self.assertIn("auto (default GPU/CPU detection)", out)

    def test_invalid_inference_device_is_rejected(self):
        with (
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as ctx,
        ):
            bootstrap.main(
                ["--inference-device", "gpu", "--offline", "--skip-tools", "--no-open"]
            )
        self.assertEqual(ctx.exception.code, 2)


@unittest.skipUnless(os.name == "nt", "PowerShell AST validation runs on Windows")
class StartOvertonePowerShellTest(unittest.TestCase):
    def _powershell(self) -> str:
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if not shell:
            self.skipTest("PowerShell executable not found")
        return shell

    def test_syntax_and_device_parameter_ast(self):
        shell = self._powershell()
        script_path = str(START_SCRIPT).replace("'", "''")
        ps_check = rf"""
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    '{script_path}', [ref]$tokens, [ref]$errors
)
if ($errors -and $errors.Count -gt 0) {{
    $errors | ForEach-Object {{ Write-Error $_.ToString() }}
    exit 1
}}
$deviceParam = $ast.ParamBlock.Parameters | Where-Object {{ $_.Name.VariablePath.UserPath -eq 'Device' }}
if (-not $deviceParam) {{
    Write-Error 'Missing -Device parameter'
    exit 2
}}
$validateSet = $deviceParam.Attributes | Where-Object {{ $_.TypeName.FullName -eq 'ValidateSet' }}
if (-not $validateSet) {{
    Write-Error 'Missing ValidateSet on -Device'
    exit 3
}}
$values = $validateSet.PositionalArguments | ForEach-Object {{ $_.Value }}
if (($values -join ',') -ne 'auto,cpu') {{
    Write-Error "Unexpected ValidateSet values: $($values -join ',')"
    exit 4
}}
Write-Output 'AST_OK'
"""
        proc = subprocess.run(
            [shell, "-NoProfile", "-Command", ps_check],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"PowerShell AST check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )
        self.assertIn("AST_OK", proc.stdout)

    def test_finally_clears_or_restores_env_var(self):
        shell = self._powershell()
        source = START_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("[string]::IsNullOrEmpty($previousDevice)", source)
        self.assertIn("$env:OVERTONE_ONNX_DEVICE = $null", source)
        self.assertIn("Inference device: CPU", source)
        self.assertIn("Inference device: auto", source)

        # Verify in PowerShell that assigning $null removes the env var instead of leaving "".
        ps_check = r"""
$env:OVERTONE_ONNX_DEVICE = 'cpu'
$previousDevice = $null
if ([string]::IsNullOrEmpty($previousDevice)) {
    $env:OVERTONE_ONNX_DEVICE = $null
}
if (Test-Path -LiteralPath 'Env:OVERTONE_ONNX_DEVICE') {
    Write-Error 'Expected env var to be removed'
    exit 1
}
$previousDevice = 'auto'
if ([string]::IsNullOrEmpty($previousDevice)) {
    $env:OVERTONE_ONNX_DEVICE = $null
} else {
    $env:OVERTONE_ONNX_DEVICE = $previousDevice
}
if ($env:OVERTONE_ONNX_DEVICE -ne 'auto') {
    Write-Error "Expected 'auto', got '$env:OVERTONE_ONNX_DEVICE'"
    exit 2
}
$env:OVERTONE_ONNX_DEVICE = $null
Write-Output 'RESTORE_OK'
"""
        proc = subprocess.run(
            [shell, "-NoProfile", "-Command", ps_check],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"PowerShell env restore check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )
        self.assertIn("RESTORE_OK", proc.stdout)


@unittest.skipUnless(os.name == "nt", "PowerShell AST validation runs on Windows")
class SetupOnnxPowerShellTest(unittest.TestCase):
    def _powershell(self) -> str:
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if not shell:
            self.skipTest("PowerShell executable not found")
        return shell

    def test_syntax_provider_param_cudnn_pin_and_pdb_skip(self):
        shell = self._powershell()
        script_path = str(SETUP_ONNX_SCRIPT).replace("'", "''")
        ps_check = rf"""
$tokens = $null
$errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile(
    '{script_path}', [ref]$tokens, [ref]$errors
)
if ($errors -and $errors.Count -gt 0) {{
    $errors | ForEach-Object {{ Write-Error $_.ToString() }}
    exit 1
}}
$providerParam = $ast.ParamBlock.Parameters | Where-Object {{ $_.Name.VariablePath.UserPath -eq 'Provider' }}
if (-not $providerParam) {{
    Write-Error 'Missing -Provider parameter'
    exit 2
}}
$validateSet = $providerParam.Attributes | Where-Object {{ $_.TypeName.FullName -eq 'ValidateSet' }}
if (-not $validateSet) {{
    Write-Error 'Missing ValidateSet on -Provider'
    exit 3
}}
$values = $validateSet.PositionalArguments | ForEach-Object {{ $_.Value }}
if (($values -join ',') -ne 'auto,cuda,dml') {{
    Write-Error "Unexpected ValidateSet values: $($values -join ',')"
    exit 4
}}
$codeText = ($tokens | Where-Object {{ $_.Kind -ne 'Comment' }} | ForEach-Object {{ $_.Text }}) -join "`n"
if ($codeText -notmatch 'nvidia-cudnn-cu13==9\.24\.0\.43') {{
    Write-Error 'Missing pinned nvidia-cudnn-cu13==9.24.0.43 in code'
    exit 5
}}
if ($codeText -match '9\.29\.') {{
    Write-Error 'Found disallowed cuDNN 9.29 reference in code'
    exit 6
}}
if ($codeText -notmatch '\.pdb') {{
    Write-Error 'Missing .pdb skip guard in code'
    exit 7
}}
$fnNames = $ast.FindAll({{ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] }}, $true) |
    ForEach-Object {{ $_.Name }}
foreach ($required in @('Test-NvidiaCudaReady', 'Install-OnnxRuntimeCuda13', 'Expand-OrtCudaZipSkipPdb')) {{
    if ($fnNames -notcontains $required) {{
        Write-Error "Missing function: $required"
        exit 8
    }}
}}
Write-Output 'AST_OK'
"""
        proc = subprocess.run(
            [shell, "-NoProfile", "-Command", ps_check],
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"PowerShell AST check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}",
        )
        self.assertIn("AST_OK", proc.stdout)

        source = SETUP_ONNX_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("htdemucs_6s_conv", source)


class FetchPretrainedModelsTest(unittest.TestCase):
    def test_models_catalog_contains_expected_entries(self):
        from ml.training import fetch_pretrained_onnx

        expected = (
            "htdemucs_6s_conv",
            "htdemucs_6s_fp32",
            "htdemucs_6s_fp16",
            "htdemucs_4s_fp16",
            "htdemucs_ft_conv",
            "melband_roformer_vocals",
            "basic_pitch",
        )
        for key in expected:
            self.assertIn(key, fetch_pretrained_onnx.MODELS)
            spec = fetch_pretrained_onnx.MODELS[key]
            self.assertTrue(
                spec["url"].startswith("https://"),
                f"{key} URL must use HTTPS: {spec['url']!r}",
            )
            self.assertTrue(
                spec["filename"].endswith(".onnx"),
                f"{key} filename must end with .onnx: {spec['filename']!r}",
            )
            self.assertIn(
                spec["license"],
                ("MIT", "Apache-2.0"),
                f"{key} must have a verified permissive license: {spec['license']!r}",
            )
        for key, spec in fetch_pretrained_onnx.MODELS.items():
            self.assertNotIn(
                "bs-roformer-sw-onnx",
                spec["url"].lower(),
                f"{key} must not reference unlicensed bs-roformer-sw-onnx",
            )


if __name__ == "__main__":
    unittest.main()
