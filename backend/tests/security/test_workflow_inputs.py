import json
import os
from pathlib import Path
import subprocess
import sys

import yaml


def test_regression_workflow_preserves_dispatch_arguments(tmp_path):
    workflow = yaml.safe_load(
        (Path(__file__).parents[3] / ".github/workflows/regression.yml").read_text()
    )
    step = next(
        step
        for step in workflow["jobs"]["build"]["steps"]
        if step["name"] == "Run tests"
    )
    dataset = 'November "release" dataset\nsecond line'
    chat_engine = "Release Candidate #2"
    script = step["run"]
    assert "${{ inputs." not in script
    assert step["env"]["REGRESSION_DATASET"] == "${{ inputs.dataset }}"
    assert step["env"]["REGRESSION_CHAT_ENGINE"] == "${{ inputs.tidbAIChatEngine }}"
    workdir = tmp_path / step["working-directory"]
    executable = workdir / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    capture = tmp_path / "arguments.json"
    executable.write_text(
        f"#!{sys.executable}\nimport json, os, sys\nwith open(os.environ['ARG_CAPTURE'], 'w') as f: json.dump(sys.argv[1:], f)\n"
    )
    executable.chmod(0o700)
    environment = os.environ | {
        "ARG_CAPTURE": str(capture),
        "REGRESSION_DATASET": dataset,
        "REGRESSION_CHAT_ENGINE": chat_engine,
        "REGRESSION_LLM_PROVIDER": "openai",
    }
    subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=workdir,
        env=environment,
        check=True,
        capture_output=True,
        timeout=10,
    )
    arguments = json.loads(capture.read_text())
    assert arguments[arguments.index("--dataset") + 1] == dataset
    assert arguments[arguments.index("--tidb-ai-chat-engine") + 1] == chat_engine
    assert arguments[arguments.index("--llm-provider") + 1] == "openai"
