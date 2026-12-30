"""Targets and fiducials in the real Slicer: every edit ends up in the service."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.slicer

OUTSIDE_POSITION_M = (0.004, -0.006, 0.008)
PHANTOM_POINTS_M = [
    (0.06125, -0.0125, 0.04775),
    (-0.033, 0.04025, 0.0185),
    (0.0055, -0.05575, -0.02025),
]


def _close(first: Any, second: Any, tolerance: float) -> bool:
    return all(math.isclose(a, b, abs_tol=tolerance) for a, b in zip(first, second, strict=True))


def _rgb(color: str) -> list[float]:
    return [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]


def test_points_are_placed_edited_excluded_and_deleted_with_the_service_agreeing(
    run_module: Any, module_service: Any, phantom_project: str
) -> None:
    service = module_service

    def get_targets() -> Any:
        return service.call("GET", f"/projects/{phantom_project}/targets")["targets"]

    def get_fiducials() -> Any:
        return service.call("GET", f"/projects/{phantom_project}/fiducials")["pairs"]

    def outside_edit() -> Any:
        target = next(item for item in get_targets() if item["role"] == "navigation")
        body = {
            "label": "Edited elsewhere",
            "frame": target["frame"],
            "position_m": list(OUTSIDE_POSITION_M),
            "source_volume_id": target["source_volume_id"],
            "role": "navigation",
            "expected_revision": target["revision"],
        }
        path = f"/projects/{phantom_project}/targets/{target['id']}"
        return service.call("PUT", path, body)["target"]

    run, result, out = run_module(
        "module_markups.py",
        service.url,
        phantom_project,
        steps={
            "get_targets": get_targets,
            "get_fiducials": get_fiducials,
            "outside_edit": outside_edit,
        },
    )
    assert run.status == 0, run.output + run.log[-4000:]

    # The image is shown at the geometry the service stores: metres there, millimetres here.
    volume = service.call("GET", f"/projects/{phantom_project}")["manifest"]["volumes"][
        "phantom_t1"
    ]
    affine_mm = np.array(volume["affine_ras_m_from_voxel"])
    affine_mm[:3, :] *= 1000.0
    assert np.allclose(result["volume_node_ijk_to_ras"], affine_mm, atol=1e-9)
    assert result["volume_dimensions"] == volume["shape_ijk"]
    assert result["place_disabled_before_showing"] == (
        "Show the image in the views first, then mark points on it."
    )
    assert result["note_while_placing"] == "Click in a slice view to place the point."

    # 1. The clicked position is stored, in metres, in the image's frame.
    (placed,) = result["target_after_place"]
    click = result["clicked_mm"]
    assert _close(
        [value * 1000 for value in placed["position_m"]], click["ras_mm"], click["mm_per_pixel"]
    )
    assert (placed["frame"], placed["source_volume_id"]) == ("image_reference", "phantom_t1")
    assert (placed["role"], placed["revision"], placed["label"]) == ("navigation", 1, "Target 1")
    assert result["selected_after_place"] == placed["id"]
    assert _close(result["scene_after_place"], [v * 1000 for v in placed["position_m"]], 1e-6)
    detail = result["detail_after_place"]
    assert detail["title"] == "Navigation target, revision 1"
    assert detail["image_title"] == "Image position, frame image_reference"
    assert [float(text) for text in detail["image_mm"]] == [
        round(value * 1000, 2) for value in placed["position_m"]
    ]
    assert detail["voxel_title"] == "Voxel index, volume phantom_t1"
    index = np.linalg.solve(
        np.array(volume["affine_ras_m_from_voxel"]), [*placed["position_m"], 1.0]
    )
    assert [float(text) for text in detail["voxel"]] == [round(value, 1) for value in index[:3]]
    assert detail["phantom_visible"] is False

    # 2. A move in the scene is stored against the revision it was made from.
    (moved,) = result["target_after_move"]
    assert _close(moved["position_m"], (0.0215, -0.04725, 0.01275), 1e-9)
    assert moved["revision"] == 2

    # 3. Label and role are edited in the panel; an evaluation target moves to its own list.
    (retitled,) = result["target_after_role"]
    assert (retitled["label"], retitled["role"]) == ("Entry point", "evaluation")
    assert _close(retitled["position_m"], (0.0215, -0.04725, 0.01275), 1e-9)
    assert result["evaluation_list_points"] == 1
    assert result["navigation_list_points"] == 0

    # 4. A stale edit is refused, said so, and the service's state is shown again.
    assert result["conflict_message"] == (
        "The service refused the edit because the object changed in the meantime (edited "
        "against revision 1, now at revision 2). Nothing was written."
    )
    assert result["conflict_action"].startswith("The current state has been loaded again.")
    assert result["conflict_support"].startswith("REVISION_CONFLICT\ntrace ")
    assert result["layout_with_error"] == []
    after = {item["label"]: item for item in result["target_after_conflict"]}
    assert _close(after["Edited elsewhere"]["position_m"], OUTSIDE_POSITION_M, 1e-12)
    assert after["Edited elsewhere"]["revision"] == 2
    assert _close(result["scene_after_conflict"], [v * 1000 for v in OUTSIDE_POSITION_M], 1e-6)
    assert result["conflict_dismissed"] is True

    # 5. Fiducial pairs: image point from the click, phantom point as entered, in metres.
    assert result["refine_default"] is True
    assert "FIDUCIAL_NOT_FOUND" in result["refine_refusal"]["support"]
    assert result["refine_refusal"]["message"]
    assert result["refine_refusal"]["action"]
    assert result["pairs_after_refusal"] == 0
    pairs = result["fiducials_after_place"]
    assert [pair["id"] for pair in pairs] == ["F1", "F2", "F3"]
    for pair, click, phantom_m in zip(
        pairs, result["fiducial_clicks_mm"], PHANTOM_POINTS_M, strict=True
    ):
        image = pair["image_point"]
        assert _close(
            [v * 1000 for v in image["position_m"]], click["ras_mm"], click["mm_per_pixel"]
        )
        assert (image["frame"], image["source_volume_id"]) == ("image_reference", "phantom_t1")
        assert pair["phantom_point"]["frame"] == "phantom"
        assert _close(pair["phantom_point"]["position_m"], phantom_m, 1e-12)
        assert (pair["included"], pair["evaluation_only"]) == (True, False)

    # 6. Excluded and evaluation-only are stored, and look different in the views.
    first, second, third = result["fiducials_after_use"]
    assert (first["included"], first["evaluation_only"]) == (False, False)
    assert (second["included"], second["evaluation_only"]) == (True, True)
    assert (third["included"], third["evaluation_only"]) == (True, False)
    assert sorted(result["fit_list"], key=lambda item: item["key"]) == [
        {"key": "fiducial:F1", "flag": False},
        {"key": "fiducial:F3", "flag": True},
    ]
    assert result["evaluation_list"] == ["fiducial:F2"]
    colors = result["list_colors"]
    assert _close(colors["targets"]["flagged"], _rgb("#16B8D4"), 1e-6)
    assert _close(colors["fiducials"]["flagged"], _rgb("#E8C547"), 1e-6)
    assert _close(colors["fiducials"]["unflagged"], _rgb("#8A8A8A"), 1e-6)
    for name in ("evaluation_targets", "evaluation_fiducials"):
        assert _close(colors[name]["flagged"], _rgb("#B07CD8"), 1e-6)
        assert _close(colors[name]["unflagged"], _rgb("#B07CD8"), 1e-6)
    assert len({colors[name]["glyph"] for name in colors}) == 3
    assert colors["fiducials"]["glyph"] != colors["evaluation_fiducials"]["glyph"]
    assert result["detail_of_fiducial"] == {
        "title": "Fiducial for evaluation only, revision 2",
        "phantom_mm": ["-33.00", " 40.25", " 18.50"],
        "phantom_title": "Phantom position, frame phantom",
    }
    assert result["fiducial_table"] == [
        ["Fiducial F1", "excluded", "\u2014"],
        ["Fiducial F2", "evaluation", "\u2014"],
        ["Fiducial F3", "fit", "\u2014"],
    ]
    for name in (
        "layout_with_points_dark",
        "layout_with_points_narrow",
        "layout_with_points_light_narrow",
    ):
        assert result[name] == [], name

    # 7. Deletions in the scene and in the panel are deletions in the service.
    assert [item["label"] for item in result["targets_after_delete"]] == ["Entry point"]
    assert [pair["id"] for pair in result["fiducials_after_delete"]] == ["F1", "F2"]
    assert any(line.startswith("Target ") and "deleted" in line for line in result["log_lines"])
    assert result["application_errors"] == []
    assert result["shutdown"] == {"stream_ended": True, "workers_ended": True}
    for name in ("markups_target_placed", "markups_conflict", "markups_fiducials", "markups_uses"):
        assert (out / f"{name}.png").stat().st_size > 10_000
