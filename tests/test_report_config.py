import json
import subprocess
import sys
from pathlib import Path


def test_report_config_emits_machine_and_effective_config():
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, str(root / "bench" / "report_config.py")],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(out.stdout)

    assert report["python"]["version"]
    assert report["packages"]["torch"]
    assert "available" in report["cuda"]
    assert "B16_PROFILE" in report["b16_effective_config"]["values"]
    assert "B16_PROFILE" in report["b16_effective_config"]["sources"]
    harness = report["b16_benchmark_harness_config"]
    assert harness["profile_b16_stage"]["chunks"] == 10
    assert harness["profile_b16_kernel"]["chunks"] == 4
    assert harness["quality"]["chunks"] == 8
    assert "compile_mode" in harness["profile_b16_stage"]
