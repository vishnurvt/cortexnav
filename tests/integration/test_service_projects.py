"""Projects, targets, fiducials and artifacts over HTTP, against the real service process."""

from __future__ import annotations

import hashlib
import json
import os
import shutil

import pytest

from mri_robot_core.errors import CortexNavError, ErrorCode
from mri_robot_service.paths import resolve_import_path


@pytest.fixture(scope="module")
def project(plain_service, shared_services, material):
    """A project with two volumes, built on disk and opened through the API."""
    directory = shared_services.data_root / "study-main"
    material.build_project(directory, project_id="prj_main")
    return plain_service.ok("POST", "/projects/open", json={"path": str(directory)})


# --------------------------------------------------------------------------------------
# Project lifecycle
# --------------------------------------------------------------------------------------


def test_a_created_project_is_saved_and_listed(plain_service):
    created = plain_service.ok("POST", "/projects", status=201, json={"name": "  Study A  "})

    project_id = created["id"]
    assert project_id.startswith("prj_")
    assert created["name"] == "Study A"
    assert created["generation"] == 0
    assert created["counts"]["targets"] == 0
    assert created["status"] == {
        "integrity_ok": True,
        "artifact_issue_count": 0,
        "unavailable_objects": [],
        "invalid_objects": [],
        "recovered_from_backup": False,
        "active_jobs": 0,
    }
    assert set(created["collection_revisions"]) >= {"targets", "fiducials", "volumes", "tracking"}
    assert all(revision == 0 for revision in created["collection_revisions"].values())
    # It exists on disk, inside the service's home.
    assert created["path"] == str(plain_service.home / "projects" / project_id)
    assert os.path.isfile(os.path.join(created["path"], "manifest.json"))

    fetched = plain_service.ok("GET", f"/projects/{project_id}")
    assert fetched["manifest"]["project_id"] == project_id
    assert fetched["manifest"]["name"] == "Study A"
    listed = plain_service.ok("GET", "/projects")["projects"]
    entry = next(item for item in listed if item["id"] == project_id)
    assert entry["directory_present"] is True
    assert entry["path"] == created["path"]


def test_a_project_id_can_be_chosen_once(plain_service, expect_error):
    plain_service.ok(
        "POST", "/projects", status=201, json={"name": "Chosen", "project_id": "prj_chosen"}
    )

    response = plain_service.post("/projects", json={"name": "Again", "project_id": "prj_chosen"})

    expect_error(response, 409, "REVISION_CONFLICT", affected="project:prj_chosen")
    assert plain_service.ok("GET", "/projects/prj_chosen")["name"] == "Chosen"


def test_the_manifest_can_be_left_out(plain_service, project):
    slim = plain_service.ok("GET", "/projects/prj_main", params={"include_manifest": "false"})

    assert slim["manifest"] is None
    assert slim["counts"]["volumes"] == 2


def test_an_opened_project_reports_its_contents_and_integrity(project, shared_services):
    assert project["id"] == "prj_main"
    assert project["path"] == str(shared_services.data_root / "study-main")
    assert project["counts"]["volumes"] == 2
    assert project["counts"]["artifacts"] == 2
    assert project["integrity"]["mode"] == "hash"
    assert project["integrity"]["artifact_count"] == 2
    assert project["integrity"]["issues"] == []
    assert project["status"]["integrity_ok"] is True
    assert project["object_revisions"]["volume:vol_t1"] == 1


def test_saving_writes_the_manifest_atomically_and_reports_it(plain_service, project):
    manifest_path = os.path.join(project["path"], "manifest.json")

    report = plain_service.ok("POST", "/projects/prj_main/save")

    with open(manifest_path, "rb") as stream:
        on_disk = stream.read()
    assert report["project_id"] == "prj_main"
    assert report["manifest_sha256"] == hashlib.sha256(on_disk).hexdigest()
    assert report["manifest_size_bytes"] == len(on_disk)
    assert 0 < report["duration_s"] < 5
    # The previous generation is kept beside it and no temporary file is left behind.
    names = set(os.listdir(project["path"]))
    assert "manifest.json.bak" in names
    assert not [name for name in names if name.endswith(".tmp")]


# --------------------------------------------------------------------------------------
# Targets
# --------------------------------------------------------------------------------------


def test_target_lifecycle_with_expected_revisions(plain_service, project, material, expect_error):
    base = "/projects/prj_main/targets"
    before = plain_service.ok("GET", base)["collection_revision"]

    created = plain_service.ok(
        "POST",
        base,
        status=201,
        json=material.target_body("Left entry", (0.0815, -0.19525, -0.008), target_id="T-left"),
    )
    assert created["target"]["id"] == "T-left"
    assert created["target"]["revision"] == 1
    assert created["target"]["position_m"] == [0.0815, -0.19525, -0.008]
    assert created["target"]["frame"] == "image_reference"
    assert created["collection_revision"] == before + 1
    assert created["valid"] is True

    # Replacing against the current revision advances it by one.
    moved = material.target_body("Left entry", (0.0822, -0.19525, -0.0075), expected_revision=1)
    updated = plain_service.ok("PUT", f"{base}/T-left", json=moved)
    assert updated["target"]["revision"] == 2
    assert updated["target"]["position_m"] == [0.0822, -0.19525, -0.0075]
    assert updated["collection_revision"] == before + 2

    # A second writer that still holds revision 1 is refused, and nothing changes.
    stale = material.target_body("Left entry", (0.5, 0.5, 0.5), expected_revision=1)
    conflict = plain_service.put(f"{base}/T-left", json=stale)
    error = expect_error(conflict, 409, "REVISION_CONFLICT", affected="target:T-left")
    assert error["details"] == {"expected_revision": 1, "current_revision": 2}
    assert error["recoverable"] is True
    current = plain_service.ok("GET", f"{base}/T-left")
    assert current["target"]["revision"] == 2
    assert current["target"]["position_m"] == [0.0822, -0.19525, -0.0075]
    assert current["collection_revision"] == before + 2

    # Deleting needs the current revision too.
    stale_delete = plain_service.delete(f"{base}/T-left", params={"expected_revision": 1})
    expect_error(stale_delete, 409, "REVISION_CONFLICT", affected="target:T-left")
    deleted = plain_service.ok("DELETE", f"{base}/T-left", params={"expected_revision": 2})
    assert deleted == {
        "deleted_id": "T-left",
        "last_revision": 2,
        "collection_revision": before + 3,
    }
    expect_error(plain_service.get(f"{base}/T-left"), 404, "NOT_FOUND", affected="target:T-left")

    # The id keeps its history: created again, it continues at revision 3.
    again = plain_service.ok(
        "POST",
        base,
        status=201,
        json=material.target_body("Left entry", (0.0815, -0.19525, -0.008), target_id="T-left"),
    )
    assert again["target"]["revision"] == 3
    plain_service.ok("DELETE", f"{base}/T-left", params={"expected_revision": 3})


def test_targets_get_an_id_when_none_is_given_and_accept_whole_numbers(
    plain_service, project, material
):
    base = "/projects/prj_main/targets"

    created = plain_service.ok(
        "POST", base, status=201, json=material.target_body("On the axis", (0, 1, -2))
    )

    target = created["target"]
    assert target["id"].startswith("tgt_")
    assert target["position_m"] == [0.0, 1.0, -2.0]
    listed = plain_service.ok("GET", base)
    assert target in listed["targets"]
    plain_service.ok("DELETE", f"{base}/{target['id']}", params={"expected_revision": 1})


def test_creating_an_existing_target_is_a_conflict(plain_service, project, material, expect_error):
    base = "/projects/prj_main/targets"
    body = material.target_body("Twice", (0.01, 0.02, 0.03), target_id="T-twice")
    plain_service.ok("POST", base, status=201, json=body)

    response = plain_service.post(base, json=body)

    error = expect_error(response, 409, "REVISION_CONFLICT", affected="target:T-twice")
    assert error["details"] == {"expected_revision": 0, "current_revision": 1}
    plain_service.ok("DELETE", f"{base}/T-twice", params={"expected_revision": 1})


def test_a_target_in_a_moving_image_uses_that_images_frame(plain_service, project, material):
    base = "/projects/prj_main/targets"

    created = plain_service.ok(
        "POST",
        base,
        status=201,
        json=material.target_body(
            "In T2", (0.012, -0.034, 0.056), target_id="T-moving", volume_id="vol_t2"
        ),
    )

    assert created["target"]["frame"] == "image_moving:vol_t2"
    plain_service.ok("DELETE", f"{base}/T-moving", params={"expected_revision": 1})


@pytest.mark.parametrize(
    ("change", "status", "code", "affected"),
    [
        ({"frame": "base_link"}, 422, "INVALID_INPUT", "body"),
        ({"frame": "image_moving:vol_t2"}, 422, "INVALID_INPUT", "body"),
        ({"frame": "scanner"}, 422, "INVALID_INPUT", "body.frame"),
        ({"source_volume_id": "vol_absent"}, 422, "INVALID_INPUT", "volume:vol_absent"),
        ({"position_m": [0.1, 0.2]}, 422, "INVALID_INPUT", "body.position_m.2"),
        ({"position_m": [0.1, "left", 0.3]}, 422, "INVALID_INPUT", "body.position_m.1"),
        ({"position_m": [0.1, 1e999, 0.3]}, 422, "INVALID_INPUT", "body.position_m.1"),
        ({"label": " "}, 422, "INVALID_INPUT", "body.label"),
        ({"role": "treatment"}, 422, "INVALID_INPUT", "body.role"),
        ({"units": "mm"}, 422, "INVALID_INPUT", "body.units"),
    ],
)
def test_an_unusable_target_is_refused_and_nothing_is_stored(
    plain_service, project, material, expect_error, change, status, code, affected
):
    base = "/projects/prj_main/targets"
    before = plain_service.ok("GET", base)
    body = {**material.target_body("Bad", (0.01, 0.02, 0.03), target_id="T-bad"), **change}

    response = plain_service.post(
        base, content=_json_with_infinity(body), headers={"Content-Type": "application/json"}
    )

    expect_error(response, status, code, affected=affected)
    assert plain_service.ok("GET", base) == before


def _json_with_infinity(body):
    """Encode a body, writing an out-of-range number the way a careless client would."""
    return json.dumps(body).replace("Infinity", "1e999").encode()


def test_updating_a_missing_target_is_not_found(plain_service, project, material, expect_error):
    body = material.target_body("Ghost", (0.01, 0.02, 0.03), expected_revision=1)

    response = plain_service.put("/projects/prj_main/targets/T-ghost", json=body)

    expect_error(response, 404, "NOT_FOUND", affected="target:T-ghost")


# --------------------------------------------------------------------------------------
# Fiducials
# --------------------------------------------------------------------------------------


def test_fiducial_set_lifecycle_with_expected_revisions(
    plain_service, project, material, expect_error
):
    base = "/projects/prj_main/fiducials"
    start = plain_service.ok("GET", base)
    assert start == {"collection_revision": 0, "pairs": []}
    pairs = [material.fiducial_pair_body(index) for index in range(5)]

    stored = plain_service.ok("PUT", base, json={"expected_revision": 0, "pairs": pairs})
    assert stored["collection_revision"] == 1
    assert [pair["id"] for pair in stored["pairs"]] == ["F1", "F2", "F3", "F4", "F5"]
    first = stored["pairs"][0]
    assert first["revision"] == 1
    assert first["image_point"]["frame"] == "image_reference"
    assert first["image_point"]["position_m"] == [0.0865, -0.11225, -0.04]
    assert first["phantom_point"]["frame"] == "phantom"
    assert first["phantom_point"]["position_m"] == [0.061, -0.012, 0.047]
    assert first["weight"] == 1.0

    # A writer that still holds revision 0 is refused and the set is unchanged.
    conflict = plain_service.put(base, json={"expected_revision": 0, "pairs": pairs[:4]})
    error = expect_error(conflict, 409, "REVISION_CONFLICT", affected="fiducials")
    assert error["details"] == {"expected_revision": 0, "current_revision": 1}
    assert plain_service.ok("GET", base) == stored

    # Sending the stored set again changes nothing.
    same = plain_service.ok("PUT", base, json={"expected_revision": 1, "pairs": pairs})
    assert same == stored

    # Moving one landmark, excluding another and dropping the last: only what changed advances.
    edited = [dict(pair) for pair in pairs[:4]]
    edited[1] = material.fiducial_pair_body(1)
    edited[1]["image_point"]["position_m"] = [0.0817, -0.1949, -0.0082]
    edited[2] = material.fiducial_pair_body(2, included=False, weight=2)
    changed = plain_service.ok("PUT", base, json={"expected_revision": 1, "pairs": edited})
    assert changed["collection_revision"] == 2
    by_id = {pair["id"]: pair for pair in changed["pairs"]}
    assert set(by_id) == {"F1", "F2", "F3", "F4"}
    assert by_id["F1"]["revision"] == 1
    assert by_id["F2"]["revision"] == 2
    assert by_id["F2"]["image_point"]["position_m"] == [0.0817, -0.1949, -0.0082]
    assert by_id["F3"]["revision"] == 2
    assert by_id["F3"]["included"] is False
    assert by_id["F3"]["weight"] == 2.0
    assert by_id["F4"]["revision"] == 1

    detail = plain_service.ok("GET", "/projects/prj_main", params={"include_manifest": "false"})
    assert detail["collection_revisions"]["fiducials"] == 2
    assert detail["object_revisions"]["fiducial_pair:F5"] == 1
    assert detail["counts"]["fiducials"] == 4


@pytest.mark.parametrize(
    ("mutate", "affected"),
    [
        (lambda pair: pair["phantom_point"].update(frame="image_reference"), "body.pairs.0"),
        (lambda pair: pair["image_point"].update(frame="phantom"), "body.pairs.0"),
        (
            lambda pair: pair["image_point"].update(frame="scanner"),
            "body.pairs.0.image_point.frame",
        ),
        (
            lambda pair: pair["image_point"].update(source_volume_id="vol_absent"),
            "volume:vol_absent",
        ),
        (lambda pair: pair.update(weight=0), "body.pairs.0.weight"),
        (
            lambda pair: pair["image_point"].update(
                covariance_m2=[[1e-6, 0, 0], [0, -1e-6, 0], [0, 0, 1e-6]]
            ),
            "body.pairs.0.image_point",
        ),
    ],
)
def test_an_unusable_fiducial_set_is_refused_whole(
    plain_service, project, material, expect_error, mutate, affected
):
    base = "/projects/prj_main/fiducials"
    before = plain_service.ok("GET", base)
    pairs = [material.fiducial_pair_body(index) for index in range(5)]
    mutate(pairs[0])

    response = plain_service.put(
        base, json={"expected_revision": before["collection_revision"], "pairs": pairs}
    )

    expect_error(response, 422, "INVALID_INPUT", affected=affected)
    assert plain_service.ok("GET", base) == before


def test_duplicate_fiducial_ids_are_refused(plain_service, project, material, expect_error):
    base = "/projects/prj_main/fiducials"
    before = plain_service.ok("GET", base)
    pairs = [material.fiducial_pair_body(0), material.fiducial_pair_body(0)]

    response = plain_service.put(
        base, json={"expected_revision": before["collection_revision"], "pairs": pairs}
    )

    expect_error(response, 422, "INVALID_INPUT", affected="fiducial_pair:F1")
    assert plain_service.ok("GET", base) == before


# --------------------------------------------------------------------------------------
# Edits appear on the event stream
# --------------------------------------------------------------------------------------


def test_edits_are_announced_with_the_request_trace_id(plain_service, shared_services, material):
    created = plain_service.ok("POST", "/projects", status=201, json={"name": "Announced"})
    directory = shared_services.data_root / "study-events"
    material.build_project(directory, project_id="prj_announce")
    plain_service.ok("POST", "/projects/open", json={"path": str(directory)})
    base = "/projects/prj_announce"
    stream = shared_services.track(plain_service.stream("prj_announce"))

    plain_service.ok(
        "POST",
        f"{base}/targets",
        status=201,
        json=material.target_body("A", (0.01, -0.02, 0.03), target_id="T-a"),
        headers={"X-Trace-Id": "edit-1"},
    )
    plain_service.ok(
        "PUT",
        f"{base}/targets/T-a",
        json=material.target_body("A", (0.011, -0.02, 0.03), expected_revision=1),
        headers={"X-Trace-Id": "edit-2"},
    )
    plain_service.ok(
        "PUT",
        f"{base}/fiducials",
        json={
            "expected_revision": 0,
            "pairs": [material.fiducial_pair_body(i, included=i != 4) for i in range(5)],
        },
        headers={"X-Trace-Id": "edit-3"},
    )
    plain_service.ok(
        "DELETE",
        f"{base}/targets/T-a",
        params={"expected_revision": 2},
        headers={"X-Trace-Id": "edit-4"},
    )
    plain_service.ok("POST", f"{base}/save", headers={"X-Trace-Id": "edit-5"})
    stream.wait_for(lambda event: event.type == "project.saved", what="the save event")

    events = [(event.type, event.data["trace_id"]) for event in stream.events]
    assert events[0][0] == "project.opened"
    assert events[1:] == [
        ("target.created", "edit-1"),
        ("target.updated", "edit-2"),
        ("fiducials.replaced", "edit-3"),
        ("target.deleted", "edit-4"),
        ("project.saved", "edit-5"),
    ]
    payloads = {event.type: event.payload for event in stream.events}
    assert payloads["target.created"] == {
        "target_id": "T-a",
        "revision": 1,
        "collection_revision": 1,
    }
    assert payloads["target.updated"]["revision"] == 2
    assert payloads["fiducials.replaced"] == {
        "collection_revision": 1,
        "previous_collection_revision": 0,
        "pair_count": 5,
        "used_pair_count": 4,
        "evaluation_pair_count": 0,
    }
    assert payloads["target.deleted"]["collection_revision"] == 3
    # Events of another project never appear on this stream.
    assert all(event.data["project_id"] == "prj_announce" for event in stream.events)
    assert created["id"] != "prj_announce"


# --------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------


def test_artifact_metadata_gives_path_hash_and_size(plain_service, project):
    listed = plain_service.ok("GET", "/projects/prj_main/artifacts")["artifacts"]

    assert len(listed) == 2
    for view in listed:
        artifact = view["artifact"]
        with open(view["path"], "rb") as stream:
            data = stream.read()
        assert view["path"] == os.path.join(project["path"], artifact["relative_path"])
        assert artifact["sha256"] == hashlib.sha256(data).hexdigest()
        assert artifact["size_bytes"] == len(data)
        assert artifact["media_type"] == "application/x-npy"
        assert artifact["relative_path"] == (
            f"artifacts/{artifact['sha256'][:2]}/{artifact['sha256']}.npy"
        )
        assert view["available"] is True
        assert view["problem"] is None
        assert view["inline_download"] is True
        assert not os.access(view["path"], os.W_OK) or os.geteuid() == 0
        single = plain_service.ok("GET", f"/projects/prj_main/artifacts/{artifact['id']}")
        assert single == view
    assert sorted(view["dependants"][0] for view in listed) == ["volume:vol_t1", "volume:vol_t2"]


def test_a_small_artifact_downloads_with_its_hash(plain_service, project):
    view = plain_service.ok("GET", "/projects/prj_main/artifacts")["artifacts"][0]
    artifact = view["artifact"]

    response = plain_service.get(f"/projects/prj_main/artifacts/{artifact['id']}/content")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-npy"
    assert response.headers["etag"] == f'"{artifact["sha256"]}"'
    assert int(response.headers["content-length"]) == artifact["size_bytes"]
    assert hashlib.sha256(response.content).hexdigest() == artifact["sha256"]


def test_an_artifact_over_the_inline_limit_is_served_by_path_only(services, material, expect_error):
    service = services.start(plain=True, CORTEXNAV_ARTIFACT_INLINE_MAX_BYTES="512")
    directory = services.data_root / "study-large"
    material.build_project(directory, project_id="prj_large")
    service.ok("POST", "/projects/open", json={"path": str(directory)})
    view = service.ok("GET", "/projects/prj_large/artifacts")["artifacts"][0]
    artifact_id = view["artifact"]["id"]

    response = service.get(f"/projects/prj_large/artifacts/{artifact_id}/content")

    assert view["inline_download"] is False
    error = expect_error(response, 422, "INVALID_INPUT", affected=f"artifact:{artifact_id}")
    assert error["details"] == {"size_bytes": view["artifact"]["size_bytes"], "max_bytes": 512}
    assert os.path.getsize(view["path"]) == view["artifact"]["size_bytes"]


@pytest.mark.failure_scenario
def test_missing_and_corrupted_artifacts_are_listed_and_the_project_still_opens(
    plain_service, project, shared_services, material, expect_error
):
    """Failure scenario: a missing or corrupted saved artifact when a project is reopened."""
    directory = shared_services.data_root / "study-damaged"
    store = material.build_project(directory, project_id="prj_damaged")
    fixed = store.manifest.volumes["vol_t1"].artifact
    moving = store.manifest.volumes["vol_t2"].artifact
    missing_path = directory / fixed.relative_path
    damaged_path = directory / moving.relative_path
    missing_path.unlink()
    os.chmod(damaged_path, 0o644)
    content = bytearray(damaged_path.read_bytes())
    content[-1] ^= 0xFF
    damaged_path.write_bytes(bytes(content))

    opened = plain_service.ok("POST", "/projects/open", json={"path": str(directory)})

    # The project opens, with both problems listed against the objects that need the files.
    assert opened["id"] == "prj_damaged"
    assert opened["counts"]["volumes"] == 2
    assert opened["status"]["integrity_ok"] is False
    assert opened["status"]["artifact_issue_count"] == 2
    assert sorted(opened["status"]["unavailable_objects"]) == ["volume:vol_t1", "volume:vol_t2"]
    issues = {issue["artifact_id"]: issue for issue in opened["integrity"]["issues"]}
    assert issues[fixed.id]["problem"] == "missing"
    assert issues[fixed.id]["code"] == "ARTIFACT_MISSING"
    assert issues[fixed.id]["dependants"] == ["volume:vol_t1"]
    assert issues[moving.id]["problem"] == "hash_mismatch"
    assert issues[moving.id]["code"] == "ARTIFACT_CORRUPTED"
    assert issues[moving.id]["expected_sha256"] == moving.sha256
    assert issues[moving.id]["actual_sha256"] == hashlib.sha256(bytes(content)).hexdigest()
    assert issues[moving.id]["dependants"] == ["volume:vol_t2"]

    # Metadata says so, and the damaged content is never served.
    views = {
        view["artifact"]["id"]: view
        for view in plain_service.ok("GET", "/projects/prj_damaged/artifacts")["artifacts"]
    }
    assert views[fixed.id]["available"] is False
    assert "missing" in views[fixed.id]["problem"]
    expect_error(
        plain_service.get(f"/projects/prj_damaged/artifacts/{fixed.id}/content"),
        404,
        "ARTIFACT_MISSING",
        affected=f"artifact:{fixed.id}",
    )
    expect_error(
        plain_service.get(f"/projects/prj_damaged/artifacts/{moving.id}/content"),
        500,
        "ARTIFACT_CORRUPTED",
        affected=f"artifact:{moving.id}",
    )
    # What does not depend on the files still works.
    plain_service.ok(
        "PUT",
        "/projects/prj_damaged/fiducials",
        json={"expected_revision": 0, "pairs": [material.fiducial_pair_body(0)]},
    )

    # Restoring the files clears the report.
    intact = shared_services.data_root / "study-main"
    assert project["path"] == str(intact)
    for reference in (fixed, moving):
        target = directory / reference.relative_path
        if target.exists():
            target.unlink()
        shutil.copyfile(intact / reference.relative_path, target)
    report = plain_service.ok("GET", "/projects/prj_damaged/integrity")
    assert report["issues"] == []
    assert report["unavailable_objects"] == []
    quick = plain_service.ok("GET", "/projects/prj_damaged/integrity", params={"mode": "presence"})
    assert quick["mode"] == "presence"


def test_a_project_can_be_moved_and_opened_from_its_new_place(
    plain_service, shared_services, material
):
    original = shared_services.data_root / "study-before-move"
    material.build_project(original, project_id="prj_moved")
    plain_service.ok("POST", "/projects/open", json={"path": str(original)})
    plain_service.ok(
        "POST",
        "/projects/prj_moved/targets",
        status=201,
        json=material.target_body("Kept", (0.02, -0.01, 0.04), target_id="T-kept"),
    )
    relocated = shared_services.data_root / "elsewhere" / "study-after-move"
    relocated.parent.mkdir()
    shutil.move(str(original), str(relocated))

    opened = plain_service.ok("POST", "/projects/open", json={"path": str(relocated)})

    assert opened["id"] == "prj_moved"
    assert opened["path"] == str(relocated)
    assert opened["status"]["integrity_ok"] is True
    assert opened["manifest"]["targets"]["T-kept"]["position_m"] == [0.02, -0.01, 0.04]
    views = plain_service.ok("GET", "/projects/prj_moved/artifacts")["artifacts"]
    assert all(view["path"].startswith(str(relocated)) for view in views)
    assert all(os.path.isfile(view["path"]) for view in views)


def test_lineage_reports_inputs_and_unknown_keys(plain_service, project, expect_error):
    lineage = plain_service.ok("GET", "/projects/prj_main/lineage", params={"key": "volume:vol_t1"})

    assert lineage["object_key"] == "volume:vol_t1"
    assert lineage["revision"] == 1
    assert lineage["valid"] is True
    assert lineage["available"] is True
    expect_error(
        plain_service.get("/projects/prj_main/lineage", params={"key": "target:T-none"}),
        404,
        "NOT_FOUND",
        affected="target:T-none",
    )


# --------------------------------------------------------------------------------------
# Path safety
# --------------------------------------------------------------------------------------


def test_opening_a_directory_outside_the_roots_is_refused(
    plain_service, tmp_path_factory, material, expect_error
):
    outside = tmp_path_factory.mktemp("outside") / "study"
    material.build_project(outside, project_id="prj_outside")

    response = plain_service.post("/projects/open", json={"path": str(outside)})

    expect_error(response, 403, "PATH_NOT_ALLOWED", affected="path")
    expect_error(plain_service.get("/projects/prj_outside"), 404, "NOT_FOUND")


def test_traversal_and_symlinks_cannot_leave_the_roots(
    plain_service, shared_services, tmp_path_factory, material, expect_error
):
    outside = tmp_path_factory.mktemp("escape") / "study"
    material.build_project(outside, project_id="prj_escape")
    link = shared_services.data_root / "link-to-outside"
    link.symlink_to(outside, target_is_directory=True)
    traversal = f"{shared_services.data_root}/../{outside.parent.name}/study"

    for path in (str(link), traversal, f"{shared_services.data_root}/study-main/../../.."):
        response = plain_service.post("/projects/open", json={"path": path})
        expect_error(response, 403, "PATH_NOT_ALLOWED", affected="path")

    relative = plain_service.post("/projects/open", json={"path": "study-main"})
    expect_error(relative, 403, "PATH_NOT_ALLOWED", affected="path")
    absent = plain_service.post(
        "/projects/open", json={"path": str(shared_services.data_root / "no-such-study")}
    )
    expect_error(absent, 404, "NOT_FOUND", affected="path")
    not_a_project = shared_services.data_root / "plain-directory"
    not_a_project.mkdir()
    expect_error(
        plain_service.post("/projects/open", json={"path": str(not_a_project)}), 404, "NOT_FOUND"
    )


def test_import_paths_must_resolve_inside_a_data_root(tmp_path):
    root = tmp_path / "data"
    other_root = tmp_path / "more-data"
    outside = tmp_path / "private"
    for directory in (root / "series", other_root, outside):
        directory.mkdir(parents=True)
    image = root / "series" / "t1.nii.gz"
    image.write_bytes(b"image bytes")
    secret = outside / "notes.txt"
    secret.write_bytes(b"not an image")
    (root / "inside-link").symlink_to(image)
    (root / "escape-link").symlink_to(secret)
    (root / "escape-directory").symlink_to(outside, target_is_directory=True)
    (root / "loop").symlink_to(root / "loop")
    roots = (root, other_root)

    # Allowed: a file or a directory inside a root, also through a link that stays inside.
    assert resolve_import_path(str(image), roots) == image
    assert resolve_import_path(str(root / "series"), roots) == root / "series"
    assert resolve_import_path(str(root / "inside-link"), roots) == image
    assert resolve_import_path(str(root / "series" / ".." / "series" / "t1.nii.gz"), roots) == image
    assert resolve_import_path(str(other_root), roots) == other_root

    refused = [
        str(secret),
        str(root / ".." / "private" / "notes.txt"),
        str(root / "escape-link"),
        str(root / "escape-directory" / "notes.txt"),
        str(root / "loop"),
        "series/t1.nii.gz",
        "",
        "   ",
        str(image) + "\x00.png",
        str(tmp_path / "data-other" / "x"),
        "/etc/passwd",
    ]
    for candidate in refused:
        with pytest.raises(CortexNavError) as caught:
            resolve_import_path(candidate, roots)
        assert caught.value.code is ErrorCode.PATH_NOT_ALLOWED, candidate
        assert caught.value.http_status == 403

    # Shell metacharacters are only characters of a file name.
    odd = root / "series" / "$(touch pwned); `id` & t1.nii"
    odd.write_bytes(b"image bytes")
    assert resolve_import_path(str(odd), roots) == odd
    assert not (tmp_path / "pwned").exists()

    with pytest.raises(CortexNavError) as missing:
        resolve_import_path(str(root / "series" / "absent.nii"), roots)
    assert missing.value.code is ErrorCode.NOT_FOUND
    with pytest.raises(CortexNavError) as unconfigured:
        resolve_import_path(str(image), ())
    assert unconfigured.value.code is ErrorCode.PATH_NOT_ALLOWED
    assert "CORTEXNAV_DATA_ROOTS" in unconfigured.value.action
