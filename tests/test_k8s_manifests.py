import yaml
from pathlib import Path

K8S_DIR = Path(__file__).resolve().parents[1] / "k8s"


def load_manifest(filename):
    with open(K8S_DIR / filename, encoding="utf-8") as file:
        return yaml.safe_load(file)


def test_deployment_manifest():
    deployment = load_manifest("deployment.yaml")

    assert deployment["kind"] == "Deployment"

    spec = deployment["spec"]
    assert spec["replicas"] == 3
    assert spec["strategy"]["type"] == "RollingUpdate"

    rolling_update = spec["strategy"]["rollingUpdate"]
    assert rolling_update["maxUnavailable"] == 0
    assert rolling_update["maxSurge"] == 1

    container = spec["template"]["spec"]["containers"][0]
    assert container["image"] == "warroom-api:v1"

    resources = container["resources"]
    assert resources["requests"]["memory"] == "128Mi"
    assert resources["requests"]["cpu"] == "100m"
    assert resources["limits"]["memory"] == "384Mi"
    assert resources["limits"]["cpu"] == "500m"

    assert container["readinessProbe"]["httpGet"]["path"] == "/health"
    assert container["livenessProbe"]["httpGet"]["path"] == "/health"

    volume_mount = container["volumeMounts"][0]
    assert volume_mount["mountPath"] == "/app/artifacts"
    assert volume_mount["readOnly"] is True


def test_service_manifest():
    service = load_manifest("service.yaml")

    assert service["kind"] == "Service"

    spec = service["spec"]
    assert spec["type"] == "NodePort"
    assert spec["selector"]["app"] == "warroom-api"

    port = spec["ports"][0]
    assert port["port"] == 8000
    assert port["targetPort"] == 8000
    assert port["nodePort"] == 30080
