"""Staging must be a copy of production's settings, without touching or resembling production otherwise."""
import copy
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "staging_config.py"

PRODUCTION = {
    "apiVersion": "serving.knative.dev/v1",
    "kind": "Service",
    "metadata": {
        "name": "fundmatch-agent",
        "resourceVersion": "abc",
        "annotations": {"run.googleapis.com/ingress": "all", "run.googleapis.com/urls": "[...]"},
    },
    "spec": {
        "template": {
            "metadata": {
                "name": "fundmatch-agent-00007-abc",
                "annotations": {
                    "autoscaling.knative.dev/minScale": "1",
                    "autoscaling.knative.dev/maxScale": "20",
                    "run.googleapis.com/base-images": '{"worker":"python313"}',
                },
            },
            "spec": {"containers": [{"image": "old", "env": [{"name": "DEMO_CODE", "value": "test-code"}]}]},
        },
        "traffic": [{"percent": 100, "revisionName": "fundmatch-agent-00007-abc"}],
    },
}


def _staging() -> dict:
    spec = importlib.util.spec_from_file_location("staging_config", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.staging_config(copy.deepcopy(PRODUCTION), "fundmatch-staging")


def test_staging_keeps_all_container_settings() -> None:
    assert _staging()["spec"]["template"]["spec"] == PRODUCTION["spec"]["template"]["spec"]


def test_staging_has_its_own_name_and_no_link_to_production() -> None:
    staging = _staging()
    assert staging["metadata"] == {"name": "fundmatch-staging", "annotations": {"run.googleapis.com/ingress": "all"}}
    assert "fundmatch-agent" not in str(staging)


def test_staging_stays_small_and_cheap() -> None:
    annotations = _staging()["spec"]["template"]["metadata"]["annotations"]
    assert "autoscaling.knative.dev/minScale" not in annotations
    assert annotations["autoscaling.knative.dev/maxScale"] == "2"
