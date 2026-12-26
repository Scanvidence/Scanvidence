"""Local workstation boundaries, with small in-memory NIfTI fixtures."""

import base64
import gzip
import json
import struct
from http.client import HTTPConnection
from threading import Thread

import pytest
from fastapi.testclient import TestClient

import server
from scanvidence.api import create_app


def volume():
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 3, 5, 5, 5, 1, 1, 1, 1)
    struct.pack_into("<hh", header, 70, 2, 8)
    struct.pack_into("<8f", header, 76, *([1] * 8))
    struct.pack_into("<f", header, 108, 352)
    header[344:348] = b"n+1\0"
    return bytes(header) + bytes(range(5)) * 25


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WEB_DIR", tmp_path)
    monkeypatch.setattr(server, "PATIENT_REGISTRY", {})
    monkeypatch.setattr(server, "REVIEW_IMPORTS", {})
    (tmp_path / "team-access").mkdir()
    (tmp_path / "team-access/login.js").write_text("private")
    for folder in ("nifti", "uploads"):
        base = tmp_path / "assets" / folder
        base.mkdir(parents=True)
        (base / "summary.json").write_text("{}")
    (tmp_path / "index.html").write_text("ok")
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.ScanvidenceHandler) as http:
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()

        def request(path="/api/upload", body=b"{}", method="POST", **headers):
            conn = HTTPConnection(*http.server_address, timeout=10)
            conn.request(
                method,
                path,
                body,
                {
                    "Origin": f"http://127.0.0.1:{http.server_port}",
                    "Content-Type": "application/json",
                    **headers,
                },
            )
            response = conn.getresponse()
            data = response.read()
            conn.close()
            return response.status, data

        try:
            yield request
        finally:
            http.shutdown()
            thread.join()


def test_local_boundaries(local):
    assert local("/", method="GET") == (200, b"ok")
    for path in [
        "/team-access/",
        "/team-access/login.js",
        "/assets/",
        "/assets/nifti/summary.json",
        "/assets/uploads/summary.json",
    ]:
        for method in ("HEAD", "GET"):
            assert local(path, method=method)[0] == 404
    for headers in [
        {"Host": "invalid.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
    ]:
        assert local(**headers)[0] == 403
    assert local(**{"Content-Type": "text/plain"})[0] == 415
    assert local(**{"Content-Length": "invalid"})[0] == 400
    assert local(**{"Content-Length": str(server.MAX_UPLOAD + 1)})[0] == 413


def test_import(local, tmp_path, monkeypatch):
    raw = volume()

    def upload(filename, data):
        return local(
            body=json.dumps(
                {"filename": filename, "content_base64": base64.b64encode(data).decode()}
            )
        )

    assert upload("../scan.nii", raw)[0] == 400
    assert upload("scan.nii", bytes(512))[0] == 422
    invalid = bytearray(raw)
    struct.pack_into("<f", invalid, 108, 352.5)
    assert upload("scan.nii", invalid)[0] == 422
    image = raw[:352] + bytes(range(125))
    monkeypatch.setattr(server, "LAST_IMAGE", {})
    assert upload("scan-t1c.nii", image)[0] == 200
    assert upload("scan-seg.nii", raw)[0] == 200
    status, payload = upload("scan.nii", gzip.compress(raw))
    assert status == 200
    assert local("/api/infer/" + json.loads(payload)["patient_id"])[0] == 200
    assert not list(tmp_path.rglob("*.nii*"))
    assert (
        local("/api/review/import?kind=mask", raw, **{"Content-Type": "application/octet-stream"})[
            0
        ]
        == 200
    )
    monkeypatch.setattr(server, "MAX_VOLUME", 400)
    assert upload("scan.nii.gz", gzip.compress(raw))[0] == 422
    assert (
        local(
            "/api/review/import?kind=mask",
            gzip.compress(raw),
            **{"Content-Type": "application/octet-stream"},
        )[0]
        == 422
    )


def test_scan_scope():
    client = TestClient(create_app())
    for name in ("../test.nii", "/test.nii", "test.txt", "nested/test.nii.gz"):
        assert (
            client.post(
                "/api/v1/detect/brain_tumor", json={"task": "brain_tumor", "scan_path": name}
            ).status_code
            == 400
        )


def test_classifier_rejects_untrusted_model_bytes(tmp_path):
    from scanvidence.tasks import BrainTumorTask

    fake_model = tmp_path / "untrusted.joblib"
    fake_model.write_bytes(b"not-the-reviewed-model")
    task = BrainTumorTask(
        segmentor_path=tmp_path / "missing.pt",
        model_path=fake_model,
        meta_path=tmp_path / "missing.json",
    )
    assert task.classifier is None


def test_segmentor_loads_with_weights_only(tmp_path):
    import torch

    from scanvidence.models.backbone import SegResNetB0
    from scanvidence.tasks import BrainTumorTask

    ckpt = tmp_path / "dummy.pt"
    torch.save(SegResNetB0().state_dict(), ckpt)
    task = BrainTumorTask(
        segmentor_path=ckpt,
        model_path=tmp_path / "missing.joblib",
        meta_path=tmp_path / "missing.json",
    )
    assert task.segmentor is not None


def test_upload_and_infer_gate_synthetic_molecular_outputs(local, monkeypatch):
    raw = volume()
    monkeypatch.setattr(server, "DEMO_MODE", False)
    status, payload = local(
        body=json.dumps({"filename": "scan.nii", "content_base64": base64.b64encode(raw).decode()})
    )
    assert status == 200
    pid = json.loads(payload)["patient_id"]
    status, infer_bytes = local(f"/api/infer/{pid}")
    assert status == 200
    body = json.loads(infer_bytes)
    assert body["research_only"] is True
    assert body["is_demo_estimate"] is False
    assert body["results"]["molecular_profile"]["mgmt_status"] is None
    assert body["results"]["molecular_profile"]["idh_status"] is None
    assert body["results"]["clinical_triage"]["abdm_sync_status"] == "DISABLED_RESEARCH_ONLY"

    monkeypatch.setattr(server, "DEMO_MODE", True)
    status, payload_demo = local(
        body=json.dumps(
            {"filename": "scan-demo.nii", "content_base64": base64.b64encode(raw).decode()}
        )
    )
    assert status == 200
    pid_demo = json.loads(payload_demo)["patient_id"]
    _, demo_bytes = local(f"/api/infer/{pid_demo}")
    demo_body = json.loads(demo_bytes)
    assert demo_body["is_demo_estimate"] is True
    assert demo_body["results"]["molecular_profile"]["source"] == "synthetic_demo_heuristic"
    assert demo_body["results"]["clinical_triage"]["abdm_sync_status"] == "DEMO_SIMULATED"


def test_health_endpoint_reports_honest_local_state(local, monkeypatch):
    monkeypatch.setattr(server, "DEMO_MODE", False)
    status, data = local("/api/health", method="GET")
    assert status == 200
    body = json.loads(data)
    assert body["research_only"] is True
    assert body["demo_mode"] is False
    assert body["bind_scope"] == "loopback_only"
    assert body["model_weights_loaded"] is False
    assert body["qpu_connected"] is False
    assert body["average_inference_latency_seconds"] is None
    assert "ibm_fez" not in json.dumps(body)
    assert "Clinical Platform" not in json.dumps(body)
