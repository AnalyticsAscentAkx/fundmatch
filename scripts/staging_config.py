"""Turn the production service description (JSON on stdin) into one for staging (JSON on stdout).

Staging gets the same settings, but its own name, no always-on instances and at most 2 instances.
"""
import json
import sys

SERVICE_ANNOTATIONS = (
    "run.googleapis.com/ingress",
    "run.googleapis.com/launch-stage",
    "run.googleapis.com/invoker-iam-disabled",
)


def staging_config(production: dict, name: str) -> dict:
    old = production["metadata"].get("annotations", {})
    template = production["spec"]["template"]
    metadata = template.get("metadata", {})
    annotations = {
        key: value for key, value in metadata.get("annotations", {}).items()
        if not key.startswith("run.googleapis.com/client-")
    }
    annotations.pop("autoscaling.knative.dev/minScale", None)
    annotations["autoscaling.knative.dev/maxScale"] = "2"
    return {
        "apiVersion": production["apiVersion"],
        "kind": production["kind"],
        "metadata": {"name": name, "annotations": {key: old[key] for key in SERVICE_ANNOTATIONS if key in old}},
        "spec": {"template": {"metadata": {"annotations": annotations}, "spec": template["spec"]}},
    }


if __name__ == "__main__":
    json.dump(staging_config(json.load(sys.stdin), sys.argv[1]), sys.stdout)
