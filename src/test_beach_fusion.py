import json

import numpy as np
import pytest

import beach_fusion
from beach_fusion import interior_tile_edges, main, merge_nested
from tracker.schema import validate_detections
from tracker.test_tracker import det, fixture


def box(coords, score=.8):
    return dict(det(0, score=score), bbox_xyxy=coords)


def inputs(root, land, water):
    for name, found in (("land", land), ("water", water)):
        (root/name).write_text(json.dumps(fixture([found])))
    (root/"poly").write_text(json.dumps([[0,100],[319,100],[319,143],[0,143]]))
    return ["--land-detections", str(root/"land"), "--water-detections", str(root/"water"),
            "--water-polygon", str(root/"poly"), "--output", str(root/"out"), "--shore-buffer-px","10"]


def run(root, land, water, *flags):
    main(inputs(root,land,water)+list(flags))
    result = json.loads((root/"out").read_text())
    validate_detections(result)
    return result["frames"][0]["detections"]


def test_dry_land_filters_only_specialists(tmp_path):
    found = run(tmp_path,[box([60,20,74,40])],[box([15,12,25,33])])
    assert len(found) == 1 and found[0]["bbox_xyxy"] == [60,20,74,40]


def test_buffer_edge_and_water_fusion(tmp_path):
    edge = [15,74,28,90]
    water = [90,105,104,121]
    found = run(tmp_path,[box(water,.7)],[box(edge),box(water,.9),box([165,70,180,89])])
    assert [d["bbox_xyxy"] for d in found] == [water,edge]
    assert found[0]["score"] == .9


@pytest.mark.parametrize(("mode","expected"), [("average", .55), ("max", .7), ("noisy_or", .82)])
def test_zone_score_modes_use_only_eligible_models(tmp_path,mode,expected):
    wet, dry = [90,105,104,121], [60,20,74,40]
    found = run(tmp_path,[box(wet,.4),box(dry,.8)],[box(wet,.7)],"--score-mode",mode)
    scores = {tuple(d["bbox_xyxy"]):d["score"] for d in found}
    assert scores[tuple(wet)] == pytest.approx(expected)
    assert scores[tuple(dry)] == pytest.approx(.8)


def test_oversized_land_and_tall_person(tmp_path):
    tall = [25,10,51,75]
    found = run(tmp_path,[box([0,0,75,50]),box([110,20,170,38]),box(tall)],[])
    assert [d["bbox_xyxy"] for d in found] == [tall]


@pytest.mark.parametrize(("aspect","score","keep"), [(1.8,.75,True),(.7,.90,False),(1.8,.25,False)])
def test_large_land_box_exception(tmp_path, aspect, score, keep):
    w = (320*144*.06/aspect)**.5
    coords = [10, 2, 10+w, 2+w*aspect]
    found = run(tmp_path,[box(coords,score)],[])
    assert bool(found) == keep


@pytest.mark.parametrize("coords", [[40,30,74,90], [40,78,99,90]])
def test_buffered_specialist_size_guard_preserves_coco(tmp_path,coords):
    found = run(tmp_path,[box(coords,.6)],[box(coords,.95)])
    assert [(d["bbox_xyxy"],d["score"]) for d in found] == [(coords,.6)]
    stats = json.loads((tmp_path/"out").read_text())["stats"]
    assert stats["rejection_counts"]["oversized_water_specialist"] == 1


def test_nested_high_score_retains_body_and_contiguous_ids(tmp_path):
    body, head = [20,30,45,90],[25,35,40,53]
    found = run(tmp_path,[box(body,.5),box(head,.95),box([108,50,122,70])],[])
    assert [d["det_id"] for d in found] == [0,1]
    assert (found[0]["bbox_xyxy"],found[0]["score"]) == (body,.95)
    assert len(merge_nested([box([0,0,100,100]),box([0,0,5,5])],.72,8)) == 2


@pytest.mark.parametrize("mismatch",["width","filename","index"])
def test_metadata_mismatch(tmp_path,mismatch):
    args = inputs(tmp_path,[],[])
    data = json.loads((tmp_path/"water").read_text())
    if mismatch == "index":
        for name in ("land","water"):
            item=json.loads((tmp_path/name).read_text())
            item["video"]["num_frames"]=2
            item["frames"][0]["frame_idx"]=int(name=="water")
            (tmp_path/name).write_text(json.dumps(item))
    else:
        data["video"][mismatch] = 480 if mismatch=="width" else "different.mp4"
        (tmp_path/"water").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        main(args)
    assert not (tmp_path/"out").exists()


def test_tiny_contained_sliver_preserves_parent_geometry_and_peak():
    body = [940, 630, 970, 716]
    head = [943.6, 634.4, 957.3, 639.7]
    kept = merge_nested([box(body, .55), box(head, .94)], .72, 8.)
    assert [(d["bbox_xyxy"], d["score"]) for d in kept] == [(body, .94)]
    assert len(merge_nested([box(body), box(head)], .72, 8., sliver_max_ratio=30.)) == 2


@pytest.mark.parametrize("width,height", [(17, 13), (12, 20), (8.7, 11.7)])
def test_contained_distant_people_keep_their_boxes(width, height):
    person = [30, 130, 30+width, 130+height]
    assert len(merge_nested([box([0, 100, 50, 170]), box(person)], .72, 8.)) == 2


def test_seam_aligned_end_slice_requires_a_shared_uncut_end():
    edges = interior_tile_edges(1920, 1080)
    fragment = box([900, 624, 919, 640])
    assert len(merge_nested([box([892, 623, 928, 705]), fragment], .72, 8., tile_edges=edges)) == 1
    assert len(merge_nested([box([892, 600, 928, 705]), fragment], .72, 8., tile_edges=edges)) == 2


@pytest.mark.parametrize("flags,strip", [([], False), (["--strip-tile-slivers"], True),
                                        (["--no-strip-tile-slivers"], False)])
def test_orphan_sliver_count_and_distant_swimmers(tmp_path, flags, strip):
    sliver = [943.6, 634.4, 957.3, 639.7]
    swimmers = [[100, 628, 114, 640], [200, 230, 214, 236], [300, 134, 317, 147],
                [400, 565, 414, 576], [500, 622, 513, 640]]
    body = [740, 630, 770, 716]
    head = [743.6, 634.4, 757.3, 639.7]
    args = inputs(tmp_path, [box(b) for b in [sliver, *swimmers]] + [box(body, .6), box(head, .95)], [])
    for name in ("land", "water"):
        p = tmp_path/name
        data = json.loads(p.read_text())
        data["video"].update(width=1920, height=1080)
        p.write_text(json.dumps(data))
    main(args + flags)
    result = json.loads((tmp_path/"out").read_text())
    validate_detections(result)
    assert result["stats"]["rejection_counts"]["tile_edge_sliver"] == int(strip)
    found = [d["bbox_xyxy"] for d in result["frames"][0]["detections"]]
    assert (sliver in found) == (not strip)
    assert all(b in found for b in swimmers)
    assert head not in found
    assert any(d["bbox_xyxy"] == body and d["score"] == .95 for d in result["frames"][0]["detections"])


def test_in_memory_fuse_frame_matches_disk_fuse(tmp_path):
    land_det = dict(det_id=0, bbox_xyxy=[10., 10., 40., 80.], score=.85, class_id=0, class_name="person")
    water_det = dict(det_id=0, bbox_xyxy=[120., 120., 140., 138.], score=.42, class_id=0, class_name="swimmer")
    water_big = dict(det_id=1, bbox_xyxy=[100., 100., 300., 230.], score=.90, class_id=0, class_name="swimmer")
    poly = [[0, 100], [320, 100], [320, 240], [0, 240]]
    poly_path = tmp_path / "water.json"
    poly_path.write_text(json.dumps(poly))
    def write_det(path, dets):
        payload = dict(
            schema_version="1.0",
            video=dict(filename="v.mp4", path="v.mp4", width=320, height=240, fps=10., num_frames=1),
            detector=dict(framework="t", model_tag="t", config="t", checkpoint="t", input_size=[320, 240], score_thr=.1),
            stats=dict(total_detections=len(dets), avg_fps=1., created_at="2026-12-10T00:00:00+09:00"),
            frames=[dict(frame_idx=0, timestamp_sec=0., detections=dets)],
        )
        path.write_text(json.dumps(payload))
    p_land, p_water, p_out = tmp_path / "land.json", tmp_path / "water_d.json", tmp_path / "fused.json"
    write_det(p_land, [land_det])
    write_det(p_water, [water_det, water_big])
    beach_fusion.main(["--land-detections", str(p_land), "--water-detections", str(p_water),
                       "--water-polygon", str(poly_path), "--max-water-specialist-area-ratio", ".025",
                       "--output", str(p_out)])
    disk_dets = json.loads(p_out.read_text())["frames"][0]["detections"]
    args = beach_fusion.default_fusion_args(max_water_specialist_area_ratio=.025)
    mem_dets = beach_fusion.fuse_frame([[land_det]], [[water_det, water_big]], 320, 240,
                                       np.asarray(poly, np.float32), args)
    assert mem_dets == disk_dets
