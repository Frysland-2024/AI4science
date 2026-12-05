from pathlib import Path
import unittest
import shutil
import subprocess
import tempfile


class StartServerArgumentForwardingTests(unittest.TestCase):
    def test_run_without_owner_evidence_stops_before_preflight(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash unavailable")
        script = Path(__file__).resolve().parents[1] / "start_server.sh"
        result = subprocess.run([bash, str(script), "--run"], text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("380-epoch paired plan is deferred", result.stdout + result.stderr)

    def test_legacy_run_and_final_block_even_with_old_evidence(self):
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash unavailable")
        script = Path(__file__).resolve().parents[1] / "start_server.sh"
        with tempfile.TemporaryDirectory() as t:
            receipt = Path(t) / "receipt.json"
            approval = Path(t) / "approval.json"
            receipt.write_text("{}", encoding="utf-8")
            approval.write_text("{}", encoding="utf-8")
            for mode, args in (("--run", ["--stage0-receipt", receipt.as_posix(),
                                           "--hpo-approval", approval.as_posix()]),
                               ("--final", ["--stage0-receipt", receipt.as_posix(),
                                             "--final-approval", approval.as_posix()])):
                result = subprocess.run([bash, str(script), mode, *args], text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("380-epoch paired plan is deferred", result.stdout + result.stderr)

    def test_study_options_reach_cpu_smoke_and_hpo_runner(self):
        script = Path(__file__).resolve().parents[1] / "start_server.sh"
        content = script.read_text(encoding="utf-8")
        self.assertIn('one_click_v11.py --mode smoke "$@"', content)
        self.assertIn('one_click_v11.py --mode run "$@"', content)
        self.assertIn('CPU_WORKERS=12', content)
        self.assertIn('--prefetch-workers=*)', content)
        self.assertIn('smoke_prefetch.py --workers "$CPU_WORKERS"', content)


class CrossPlatformCpuDefaultTests(unittest.TestCase):
    def test_python_runner_cloud_default_matches_windows(self):
        source = (Path(__file__).resolve().parents[1] / "one_click_v11.py").read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--prefetch-workers",type=int,default=12)',source)
        self.assertIn('parser.add_argument("--prefetch-batches",type=int,default=4)',source)
        self.assertIn('parser.add_argument("--worker-peak-cache",type=int,default=64)',source)
        self.assertIn('parser.add_argument("--native-threads",type=int,default=1)',source)


class WindowsCpuProfileTests(unittest.TestCase):
    def test_auto_profile_is_host_specific_and_resource_only(self):
        text = (Path(__file__).resolve().parents[1] / "start_windows.ps1").read_text(encoding="utf-8")
        self.assertIn("7945HX", text)
        self.assertIn('$resolvedProfile = "conservative"', text)
        self.assertNotIn('minimal2', text)
        self.assertNotIn('$ramBytes -lt 30GB', text)
        self.assertIn('"performance12"', text)  # cuifa preliminary baseline
        self.assertIn('"aggressive16"', text)  # optional unverified CPU scale
        self.assertIn('"--prefetch-workers" = "16"', text)
        self.assertIn('"--worker-peak-cache" = "32"', text)
        self.assertIn('"--prefetch-workers" = "12"', text)
        self.assertIn('"--prefetch-batches" = "4"', text)
        self.assertIn('"--worker-peak-cache" = "64"', text)
        self.assertIn('"--native-threads" = "1"', text)
        self.assertNotIn('"--prefetch-workers" = "2"', text)
        self.assertIn('if ($resolvedProfile -in @("conservative", "ryzen7945hx", "performance12"))', text)
        self.assertIn('$provided -notcontains [string]$flag', text)  # explicit overrides
        self.assertIn('$availableGiB -lt $thresholdGiB', text)
        self.assertIn('if ($resolvedProfile -eq "aggressive16") { 18 } else { 14 }', text)
        self.assertIn('$Mode -eq "hpo" -and $resolvedProfile -eq "aggressive16"', text)
        self.assertIn('one_click_v11.py", "--mode", "plan"', text)
        self.assertIn('one_click_v11.py", "--mode", "run"', text)
        self.assertIn('Stage0Receipt',text)
        self.assertIn('HpoApproval',text)
        self.assertIn('--stage0-receipt',text)
        self.assertIn('--hpo-approval',text)


if __name__ == "__main__":
    unittest.main()
