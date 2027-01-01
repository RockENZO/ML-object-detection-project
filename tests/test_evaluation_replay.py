"""Synthetic runs exercise scoring and provenance without weights or video decoding."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from match_analysis.evaluation import evaluate, freeze, verify_evaluation


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


class ReplayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        video = root / "video"
        video.write_bytes(b"synthetic")
        self.annotations = root / "labels.json"
        self.partition = root / "partition.json"
        self.report = root / "report.json"
        self.run_dir = root / "run"
        shots = self.run_dir / "shots"
        shots.mkdir(parents=True)
        self.shot = shots / "000000.jsonl"
        self.events = self.run_dir / "events.json"
        self.checkpoint = self.run_dir / "checkpoint.json"
        self.inputs = self.run_dir, self.annotations, self.partition, self.report
        clip = {"clip_id": "clip", "match_id": "match"}
        event = {"from_team": "A", "to_team": "B", "timestamp": 1}
        write(self.annotations, {**clip, "frames": [{"frame_index": 0}], "transitions": [event]})
        sources = root / "sources.json"
        write(sources, [{**clip, "video": str(video), "annotations": str(self.annotations)}])
        source = freeze(sources, self.partition)["sources"][0]
        write(self.run_dir / "manifest.json", {
            "signature": {"video_sha256": source["video_sha256"]}, "processed_samples": 2,
        })
        write(self.checkpoint, {"complete": True, "shot": 2, "processed_samples": 2})
        for i in range(2):
            write(shots / f"{i:06d}.jsonl", {"frame_index": i, "shot": i, "people": []})
        write(self.events, [event])

    def test_read_only_cli_and_modified_metric(self):
        result = evaluate(*self.inputs)
        before = self.report.read_bytes()
        cmd = [sys.executable, "-m", "match_analysis", "verify-evaluation",
               "--run", self.run_dir, "--annotations", self.annotations,
               "--partition", self.partition, "--report", self.report]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout), {
            "consistent": True, "report_sha256": hashlib.sha256(before).hexdigest(),
            "annotated_frames": 1,
        })
        self.assertEqual(before, self.report.read_bytes())
        self.assertEqual(result["metrics"]["transitions"]["true_positives"], 1)
        result["metrics"]["transitions"]["true_positives"] = True
        write(self.report, result)
        with self.assertRaisesRegex(ValueError, "differs from replay"):
            verify_evaluation(*self.inputs)

    def test_byte_changes_even_if_scores_match(self):
        evaluate(*self.inputs)
        for path in [self.events, self.shot, self.checkpoint,
                     self.run_dir / "manifest.json", self.partition]:
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(b" " + before)
                with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                    verify_evaluation(*self.inputs)
                path.write_bytes(before)

    def test_scores_and_hashes_share_a_snapshot(self):
        original = Path.read_bytes
        snapshots = {p: original(p) for p in (self.annotations, self.partition, self.events)}

        def replace(path):
            data = original(path)
            if path in snapshots:
                path.write_bytes(b"{}")
            return data

        with patch.object(Path, "read_bytes", replace):
            report = evaluate(*self.inputs)
        for key, path in [("annotation", self.annotations), ("partition", self.partition)]:
            self.assertEqual(report[key + "_sha256"], hashlib.sha256(snapshots[path]).hexdigest())
        self.assertEqual(report["run_inputs_sha256"]["events"],
                         hashlib.sha256(snapshots[self.events]).hexdigest())

    def test_bad_frame_inventory_cannot_publish(self):
        for invalid in [1, False, -1, 0.0]:
            with self.subTest(index=invalid):
                write(self.shot, {"frame_index": invalid, "shot": 0, "people": []})
                with self.assertRaisesRegex(ValueError, "prediction frame"):
                    evaluate(*self.inputs)
        self.shot.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Empty prediction shot"):
            evaluate(*self.inputs)
        self.shot.unlink()
        with self.assertRaisesRegex(ValueError, "shot count"):
            evaluate(*self.inputs)
        self.assertFalse(self.report.exists())

    def test_checkpoint_counts_and_shot_membership(self):
        write(self.checkpoint, {"complete": True, "shot": 2, "processed_samples": 3})
        with self.assertRaisesRegex(ValueError, "processed_samples"):
            evaluate(*self.inputs)
        write(self.shot, {"frame_index": 0, "shot": 1, "people": []})
        with self.assertRaisesRegex(ValueError, "different shot"):
            evaluate(*self.inputs)
        self.shot.rename(self.shot.with_name("000003.jsonl"))
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            evaluate(*self.inputs)

    def test_legacy_and_ambiguous_report(self):
        write(self.report, {"status": "experimental"})
        with self.assertRaisesRegex(ValueError, "lacks run input hashes"):
            verify_evaluation(*self.inputs)
        self.report.write_text('{"status": 1, "status": 2}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            verify_evaluation(*self.inputs)

    def test_ambiguous_or_unbound_source(self):
        frozen = json.loads(self.partition.read_text())
        source = frozen["sources"][0]
        write(self.partition, {"sources": [source, source]})
        with self.assertRaisesRegex(ValueError, "one matching clip"):
            evaluate(*self.inputs)
        del source["video_sha256"]
        write(self.partition, frozen)
        write(self.run_dir / "manifest.json", {"signature": {"video_sha256": None}})
        with self.assertRaisesRegex(ValueError, "Video or annotation"):
            evaluate(*self.inputs)

    def test_concurrent_writer_keeps_its_file(self):
        original = Path.open

        def race(path, mode="r", *args, **kwargs):
            if path == self.report and mode == "x":
                path.write_text("other result")
            return original(path, mode, *args, **kwargs)

        with patch.object(Path, "open", race), self.assertRaisesRegex(ValueError, "output exists"):
            evaluate(*self.inputs)
        self.assertEqual(self.report.read_text(), "other result")

    def set_people(self, actual, observed, index=0):
        labels = json.loads(self.annotations.read_text())
        labels["frames"] = [f for f in labels["frames"] if f["frame_index"] != index]
        labels["frames"].append({"frame_index": index, "people": actual})
        write(self.annotations, labels)
        self.partition.unlink()
        freeze(self.partition.parent / "sources.json", self.partition)
        write(self.shot.with_name(f"{index:06d}.jsonl"), {
            "frame_index": index, "shot": index, "people": observed,
        })

    def test_repeated_person_cannot_inflate_idf1(self):
        person = {"id": 7, "role": "player", "bbox": [0, 0, 10, 20]}
        track = dict(person, observation="observed")
        for truth, output, side in [
            ([person, person], [track, track], "annotation"),
            ([person, dict(person, id=" 7 ", role="referee")], [track], "annotation"),
            ([person], [track, dict(track, id="7")], "prediction"),
        ]:
            self.set_people(truth, output)
            with self.subTest(side=side), self.assertRaisesRegex(
                ValueError, f"Duplicate person ID in {side} frame 0"
            ):
                evaluate(*self.inputs)
            self.assertFalse(self.report.exists())

    def test_reuse_across_frames_and_ignore_motion_estimates(self):
        person = {"id": 1, "role": "player", "bbox": [0, 0, 10, 20]}
        estimated = {"observation": "predicted", "id": "other", "bbox": None}
        for i, track_id in enumerate([7, "7"]):
            self.set_people([person], [dict(person, id=track_id, observation="observed"), estimated], i)
        metrics = evaluate(*self.inputs)["metrics"]
        self.assertEqual(metrics["identity_counts"], {"IDTP": 2, "IDFP": 0, "IDFN": 0})
        self.assertEqual(metrics["tracking_idf1"], 1)
        self.assertTrue(verify_evaluation(*self.inputs)["consistent"])

    def test_invalid_person_fields_do_not_silently_change_denominators(self):
        person = {"id": 0, "role": "player", "bbox": [0, 0, 10, 20]}
        track = dict(person, observation="observed")
        for bad in [{"id": None}, {"id": False}, {"id": " "}, {"id": 1.5},
                    {"role": ""}, {"bbox": None}, {"bbox": [0, 0, 0, 20]},
                    {"bbox": [0, 0, True, 20]}, {"bbox": [0, 0, float("inf"), 20]},
                    {"observation": "typo"}]:
            self.set_people([person], [dict(track, **bad)])
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "prediction frame 0"):
                evaluate(*self.inputs)
            self.assertFalse(self.report.exists())

    def test_replay_rejects_duplicate_in_changed_shot_without_rewriting_report(self):
        person = {"id": 0, "role": "player", "bbox": [0, 0, 10, 20]}
        track = dict(person, observation="observed")
        self.set_people([person], [track])
        evaluate(*self.inputs)
        before = self.report.read_bytes()
        write(self.shot, {"frame_index": 0, "shot": 0, "people": [track, track]})
        with self.assertRaisesRegex(ValueError, "Duplicate person ID"):
            verify_evaluation(*self.inputs)
        self.assertEqual(self.report.read_bytes(), before)

    def test_gsr_conversion_rejects_missing_and_duplicate_track_ids(self):
        from tools.convert_gsr import convert

        root = self.partition.parent
        row = {"image_id": 1, "track_id": 1, "attributes": {"role": "player"},
               "bbox_image": {"x": 1, "y": 2, "w": 10, "h": 12}}
        for identity in [None, False, "1"]:
            write(root / "gsr.json", {
                "info": {"version": 1.3, "frame_rate": 25, "name": "fixture", "game_id": "1"},
                "images": [{"image_id": 1, "file_name": "000001.jpg"}],
                "annotations": [row, dict(row, track_id=identity)],
            })
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "GSR frame 0"):
                convert(root / "gsr.json", root / "video", root / "converted.json")
            self.assertFalse((root / "converted.json").exists())
