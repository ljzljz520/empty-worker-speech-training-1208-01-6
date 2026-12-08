"""Tests for the recording-studio maintenance ticket system.

All tests run on the Python standard library only and use temporary
directories.  The generated blind corpus is exercised at ``n_each=1`` to keep
the suite fast; the production ``blind`` command defaults to 12 per family and
is validated separately (``python -m voicebatch.studio.cli blind``).
"""

from __future__ import annotations

import array
import contextlib
import json
import math
import os
import shutil
import tempfile
import unittest
import urllib.request

from voicebatch import audio as voice_audio
from voicebatch.cli import main as toplevel_main
from voicebatch.studio import cli as studio_cli
from voicebatch.studio.blindcorpus import generate_blind_case
from voicebatch.studio.detector import Episode, TrackMonitor, classify_episode
from voicebatch.studio.evaluate import (
    evaluate_isolation,
    latency_benchmark,
    memory_stress,
    run_blind_evaluation,
    run_gates,
)
from voicebatch.studio.presence import PresenceEvent, PresenceLog, load_presence_file, parse_time
from voicebatch.studio.reviewer import DutyOfficer, Reviewer
from voicebatch.studio.server import serve
from voicebatch.studio.system import StudioSystem
from voicebatch.studio.tickets import TicketBook
from voicebatch.studio.types import TicketStatus
from voicebatch.studio import wavio

SR = 48000


def write_tone_wav(path: str, duration_s: float, freq: float = 440.0, amp: float = 0.3) -> str:
    n = int(round(duration_s * SR))
    frames = array.array("h")
    for i in range(n):
        v = amp * math.sin(2.0 * math.pi * freq * i / SR)
        frames.append(int(max(-1.0, min(1.0, v)) * 32767))
    return wavio.write_wav(path, frames.tobytes(), SR, channels=1)


def write_voice_then_dead(path: str, voice_s: float, total_s: float, amp: float = 0.3) -> str:
    n = int(round(total_s * SR))
    dead_frame = int(round(voice_s * SR))
    frames = array.array("h", [0]) * n
    for i in range(min(dead_frame, n)):
        v = amp * (0.7 * math.sin(2 * math.pi * 160.0 * i / SR)
                   + 0.3 * math.sin(2 * math.pi * 240.0 * i / SR))
        frames[i] = int(max(-1.0, min(1.0, v)) * 32767)
    return wavio.write_wav(path, frames.tobytes(), SR, channels=1)


class WavLayerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-studio-wav-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_info_rms_and_block_iteration(self):
        path = os.path.join(self.tmp, "tone.wav")
        write_tone_wav(path, 0.5)
        info = wavio.wav_info(path)
        self.assertEqual(info.rate if hasattr(info, "rate") else info.framerate, SR)
        self.assertEqual(info.channels, 1)
        self.assertAlmostEqual(info.duration, 0.5, places=3)
        blocks = list(wavio.iter_mono_blocks(path, block_s=0.02))
        self.assertEqual(len(blocks), 25)
        self.assertGreater(blocks[0].rms, 0.1)
        silence = os.path.join(self.tmp, "sil.wav")
        wavio.write_silence_wav(silence, 0.1)
        sblocks = list(wavio.iter_mono_blocks(silence))
        self.assertTrue(all(b.rms == 0.0 and b.peak == 0.0 for b in sblocks))

    def test_rms_peak_raw_bytes(self):
        rms, peak = wavio.rms_peak(b"\x00\x00" * 960, 2)
        self.assertEqual((rms, peak), (0.0, 0.0))
        arr = array.array("h", (int(0.2 * 32767 * math.sin(2 * math.pi * 440 * i / SR))
                                for i in range(960)))
        rms, peak = wavio.rms_peak(arr.tobytes(), 2)
        self.assertGreater(rms, 0.1)
        self.assertGreater(peak, 0.15)

    def test_refine_onset_is_sample_accurate(self):
        path = os.path.join(self.tmp, "unplug.wav")
        write_voice_then_dead(path, voice_s=0.5, total_s=1.0)
        refined = wavio.refine_dead_onset(path, 0.5, channel=0, search_s=0.1)
        self.assertLess(abs(refined - 0.5), 1.0 / SR + 1e-4, f"refined={refined}")

    def test_window_extract_is_playable(self):
        path = os.path.join(self.tmp, "x.wav")
        write_voice_then_dead(path, 0.8, 1.6)
        out = os.path.join(self.tmp, "clip.wav")
        wavio.extract_window(path, 0.3, 1.1, out, channel=0)
        self.assertTrue(voice_audio.is_playable(out))
        pcm, rate, ch = wavio.read_window_pcm(path, 0.4, 0.6, channel=0)
        self.assertEqual(rate, SR)
        self.assertEqual(ch, 1)
        self.assertEqual(len(pcm), int(0.2 * SR) * 2)


class PresenceParsingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-studio-pres-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_parse_time_variants(self):
        self.assertAlmostEqual(parse_time(12.5), 12.5)
        self.assertAlmostEqual(parse_time(1_700_000_000_000), 1_700_000_000.0)
        self.assertAlmostEqual(parse_time("00:01:30"), 90.0)
        self.assertAlmostEqual(parse_time("1970-01-01T00:00:05"), 5.0)

    def test_jsonl_chinese_and_csv(self):
        jsonl = os.path.join(self.tmp, "presence.jsonl")
        with open(jsonl, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"棚号": "S1", "话筒": "mic-3", "时刻": 1.0, "状态": "在场"},
                               ensure_ascii=False) + "\n")
            fh.write(json.dumps({"studio_id": "S1", "device_id": "mic-3", "t": 2.0,
                                 "state": "cable_unplugged"}, ensure_ascii=False) + "\n")
        events = load_presence_file(jsonl)
        self.assertEqual(len(events), 2)
        log = PresenceLog(events)
        self.assertTrue(log.state_at("S1", "mic-3", 1.5))
        self.assertFalse(log.state_at("S1", "mic-3", 2.5))
        off = log.offline_at_near("S1", "mic-3", 2.05, tol=0.6)
        self.assertIsNotNone(off)
        self.assertAlmostEqual(off.t, 2.0)

        csv_path = os.path.join(self.tmp, "devices.csv")
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
            fh.write("studio_id,device_id,time,present\n")
            fh.write("S2,mic-1,0.5,在线\n")
        csv_events = load_presence_file(csv_path)
        self.assertEqual(csv_events[0].studio_id, "S2")
        self.assertTrue(csv_events[0].present)


class DetectorClassificationTests(unittest.TestCase):
    def _loud_then(self, dead_rms, dead_blocks, loud_blocks=30, block_s=0.02):
        mon = TrackMonitor("mic-x", channel=2, block_s=block_s)
        confirmed = []
        for k in range(loud_blocks):
            t = k * block_s
            for kind, ep in mon.push(t, 0.2, 0.3):
                if kind == "confirmed":
                    confirmed.append(ep)
        dead_start = loud_blocks * block_s
        for k in range(dead_blocks):
            t = (loud_blocks + k) * block_s
            for kind, ep in mon.push(t, dead_rms, dead_rms * 2):
                if kind == "confirmed":
                    confirmed.append(ep)
        ended = []
        for _kind, ep in mon.finish():
            ended.append(ep)
        return mon, confirmed, ended, dead_start

    def test_persistent_zero_with_offline_record_is_unplug(self):
        mon, confirmed, ended, onset = self._loud_then(0.0, 60)
        self.assertEqual(len(confirmed), 1)
        ep = confirmed[0]
        self.assertAlmostEqual(ep.start_t, onset, places=4)
        self.assertEqual(ep.device_id, "mic-x")
        self.assertTrue(ep.key.startswith("mic-x|loss@"))
        self.assertEqual(len(ended), 1)  # persists to EOF -> finish closes it
        presence = PresenceLog([
            PresenceEvent("ST", "mic-x", 0.0, True),
            PresenceEvent("ST", "mic-x", onset, False, source="presence.jsonl"),
        ])
        kind, cls, conf, ev = classify_episode(ended[0], presence, "ST", "mic-x", duration_s=2.0)
        self.assertEqual(kind, "mic_disconnect")
        self.assertEqual(cls, "mic_disconnect")
        self.assertGreaterEqual(conf, 0.9)
        self.assertIsNotNone(ev["presence_offline_t"])

    def test_bounded_quiet_gap_with_presence_is_actor_silence(self):
        mon = TrackMonitor("mic-y", channel=0)
        events = []
        bs = 0.02
        for k in range(30):  # loud speech ~0.6s
            events.extend(mon.push(k * bs, 0.2, 0.3))
        gap_start = 30 * bs
        for k in range(45):  # 0.9s room-tone-only gap
            events.extend(mon.push((30 + k) * bs, 0.004, 0.02))
        for k in range(20):  # speech returns
            events.extend(mon.push((75 + k) * bs, 0.2, 0.3))
        finished = list(mon.finish())
        episodes = mon.episodes
        self.assertTrue(any(ep.end_t is not None for ep in episodes))
        gap_ep = next(ep for ep in episodes if ep.start_t == gap_start or abs(ep.start_t - gap_start) < 0.05)
        presence = PresenceLog([PresenceEvent("ST", "mic-y", 0.0, True),
                               PresenceEvent("ST", "mic-y", 1.0, True)])
        kind, cls, conf, ev = classify_episode(gap_ep, presence, "ST", "mic-y", duration_s=2.0)
        self.assertEqual(cls, "actor_silence")
        self.assertGreaterEqual(conf, 0.75)
        self.assertTrue(ev["recovered"])

    def test_short_ambient_eof_tail_is_not_unplug(self):
        ep = type("E", (), {
            "start_t": 1.92, "end_t": None, "n_blocks": 4, "dead_blocks": 4,
            "zero_blocks": 0, "min_rms": 0.0035, "mean_rms": 0.0036,
            "prev_rms": 0.2, "next_rms": None, "has_speech_before": True,
            "has_speech_after": False, "duration_s": 0.08,
        })()
        kind, cls, conf, _ev = classify_episode(ep, None, "ST", "mic-z", duration_s=2.0)
        self.assertEqual(cls, "actor_silence")

    def test_quiet_preroll_unplug_keeps_speech_memory_across_second_boundary(self):
        # Mirrors a real corpus segment: ~0.88 s of speech, one quiet
        # room-tone block right before the pull at 0.92 s, then exact zeros
        # to EOF.  The confirmation lands after a block index divisible by
        # 50; the old boundary reset wiped the pre-onset speech flag.
        mon = TrackMonitor("mic-q", channel=0)
        confirmed = []
        bs = 0.02
        for i in range(45):  # loud speech blocks, indices 1..45
            confirmed.extend(
                ev for kind, ev in mon.push(i * bs, 0.1, 0.2) if kind == "confirmed"
            )
        for kind, ev in mon.push(0.90, 0.0078, 0.01):  # quiet phrase tail, still live
            if kind == "confirmed":
                confirmed.append(ev)
        for i in range(46, 166):  # exact-zero unplug region through ~3.3 s
            for kind, ev in mon.push(i * bs, 0.0, 0.0):
                if kind == "confirmed":
                    confirmed.append(ev)
        ended = [ev for _kind, ev in mon.finish()]
        self.assertEqual(len(confirmed), 1)
        ep = ended[0]
        self.assertAlmostEqual(ep.start_t, 0.92, places=4)
        self.assertTrue(ep.has_speech_before, "pre-onset speech memory must survive")
        presence = PresenceLog([
            PresenceEvent("ST", "mic-q", 0.0, True),
            PresenceEvent("ST", "mic-q", 0.929, False, source="presence.jsonl"),
        ])
        kind, cls, conf, ev = classify_episode(ep, presence, "ST", "mic-q")
        self.assertEqual(kind, "mic_disconnect")
        self.assertEqual(cls, "mic_disconnect")
        self.assertGreaterEqual(conf, 0.95)
        self.assertAlmostEqual(ev["presence_offline_t"], 0.929, places=3)

    def test_decisive_unplug_rule_does_not_require_loud_speech_before(self):
        ep = Episode(
            key="mic-r|loss@46", device_id="mic-r", channel=0,
            start_t=0.92, confirmed_t=1.02, n_blocks=104, dead_blocks=104,
            zero_blocks=103, min_rms=0.0, mean_rms=2.3e-05, prev_rms=0.0078,
            has_speech_before=False,
        )
        presence = PresenceLog([
            PresenceEvent("ST", "mic-r", 0.0, True),
            PresenceEvent("ST", "mic-r", 0.929, False),
        ])
        kind, cls, conf, ev = classify_episode(ep, presence, "ST", "mic-r")
        self.assertEqual((kind, cls), ("mic_disconnect", "mic_disconnect"))
        self.assertGreaterEqual(conf, 0.95)
        self.assertEqual(ev["presence_offline_t"], 0.929)


class MultichannelLayoutTests(unittest.TestCase):
    """A single interleaved 8-channel 48 kHz WAV must map per-channel."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-studio-mc-")
        os.makedirs(os.path.join(self.tmp, "audio"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_single_8channel_wav_unplug_maps_to_right_device(self):
        sr = SR
        duration = 2.0
        n = int(sr * duration)
        loss = 0.8
        loss_frame = int(loss * sr)
        dead_ch = 3
        channels = []
        for ch in range(8):
            f0 = 150.0 + 40.0 * ch
            samples = array.array("h")
            for i in range(n):
                if ch == dead_ch and i >= loss_frame:
                    v = 0.0
                else:
                    t = i / sr
                    v = 0.25 * (
                        0.7 * math.sin(2 * math.pi * f0 * t)
                        + 0.3 * math.sin(2 * math.pi * f0 * 1.5 * t)
                    )
                samples.append(int(max(-1.0, min(1.0, v)) * 32767))
            channels.append(samples)
        interleaved = array.array("h")
        for i in range(n):
            for ch in range(8):
                interleaved.append(channels[ch][i])
        wav_path = os.path.join(self.tmp, "audio", "mix8.wav")
        wavio.write_wav(wav_path, interleaved.tobytes(), sr, channels=8)

        case = {
            "studio_id": "STUDIO-MC",
            "channels": 8,
            "duration_s": duration,
            "expected_devices": [
                {"device_id": f"mic-{c + 1}", "channel": c, "file": "audio/mix8.wav"}
                for c in range(8)
            ],
        }
        with open(os.path.join(self.tmp, "case.json"), "w", encoding="utf-8") as fh:
            json.dump(case, fh)
        with open(os.path.join(self.tmp, "presence.jsonl"), "w", encoding="utf-8") as fh:
            for c in range(8):
                fh.write(json.dumps({
                    "studio_id": "STUDIO-MC", "device_id": f"mic-{c + 1}",
                    "t": 0.0, "state": "present",
                }) + "\n")
            fh.write(json.dumps({
                "studio_id": "STUDIO-MC", "device_id": "mic-4",
                "t": loss, "state": "offline", "event": "cable_unplugged",
            }) + "\n")

        system = StudioSystem()
        system.load_root(self.tmp)
        rt = next(iter(system.studios.values()))
        self.assertEqual(rt.studio_id, "STUDIO-MC")
        rt.scan()
        DutyOfficer(rt.book, officer="mc-test").auto_adjudicate_all()

        dispatched = [t for t in rt.book.tickets.values()
                      if t.status == TicketStatus.DISPATCHED.value]
        self.assertEqual({t.device_id for t in dispatched}, {"mic-4"})
        ticket = dispatched[0]
        self.assertEqual(ticket.channel, 3)
        self.assertLess(abs(ticket.lost_at - loss), 0.25)
        self.assertGreaterEqual(ticket.confidence, 0.9)
        self.assertTrue(ticket.evidence.get("onset_refined"))
        self.assertIs(rt._device_source["mic-4"], rt.sources[0])


class TicketBookWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-studio-book-")
        self.book = TicketBook("STUDIO-T", prefix="STUDIO-T")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_dedupe_transitions_and_json_roundtrip(self):
        t1, created1 = self.book.open_ticket(
            "STUDIO-T|mic-1|loss@40", "mic-1", "panel-1", "mic_disconnect",
            channel=0, lost_at=0.8, suggested_class="mic_disconnect")
        self.assertTrue(created1)
        t2, created2 = self.book.open_ticket(
            "STUDIO-T|mic-1|loss@40", "mic-1", "panel-1", "mic_disconnect",
            channel=0, lost_at=0.81)
        self.assertFalse(created2)
        self.assertEqual(t1.ticket_id, t2.ticket_id)
        self.book.dispatch(t1.ticket_id, officer="值班员", note="确认拔线")
        self.assertEqual(self.book.get(t1.ticket_id).status, TicketStatus.DISPATCHED.value)
        path = os.path.join(self.tmp, "ledger.json")
        self.book.save_json(path)
        reloaded = TicketBook.load_json(path)
        self.assertEqual(len(reloaded.tickets), 1)
        self.assertEqual(reloaded.get_by_key("STUDIO-T|mic-1|loss@40").ticket_id, t1.ticket_id)
        self.assertEqual(reloaded.get(t1.ticket_id).history[-1]["action"], "dispatch")

    def test_cancel_and_clear(self):
        t, _ = self.book.open_ticket("k2", "mic-2", "panel-1", "actor_silence",
                                     suggested_class="actor_silence")
        self.book.cancel(t.ticket_id)
        self.assertEqual(self.book.get(t.ticket_id).status, TicketStatus.CANCELLED.value)
        t3, _ = self.book.open_ticket("k3", "mic-3", "panel-1", "track_missing",
                                      suggested_class="late_track")
        self.book.clear_false_alarm(t3.ticket_id, "late_recording_normal")
        self.assertEqual(self.book.get(t3.ticket_id).status, TicketStatus.CLEARED.value)
        self.assertEqual(self.book.summary()["cleared"], 1)


class ReviewerDecisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-studio-review-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_audition_clip_and_dispatch_decision(self):
        wav = os.path.join(self.tmp, "mic-3.wav")
        write_voice_then_dead(wav, voice_s=0.8, total_s=1.6)
        book = TicketBook("STUDIO-R", prefix="STUDIO-R")
        ticket, _ = book.open_ticket(
            "k-loss", "mic-3", "panel-r", "mic_disconnect", channel=2,
            lost_at=0.8, suggested_class="mic_disconnect", source_files=[wav],
            evidence={"source_path": wav, "presence_offline_t": 0.8})
        aud = Reviewer(out_dir=self.tmp).audition(
            book, ticket.ticket_id, before_s=0.5, after_s=0.5)
        self.assertTrue(os.path.exists(aud.path))
        self.assertTrue(voice_audio.is_playable(aud.path))
        self.assertGreater(aud.before_rms or 0.0, 0.02)
        self.assertIsNotNone(aud.gap_rms)
        self.assertLess(aud.gap_rms, 0.002)
        self.assertEqual(aud.verdict_hint, "mic_disconnect")
        self.assertEqual(book.get(ticket.ticket_id).status, TicketStatus.REVIEWING.value)
        officer = DutyOfficer(book, officer="测试值班员")
        decided = officer.decide(ticket.ticket_id, "dispatch", note="试听确认死静", audition=False)
        self.assertEqual(decided.status, TicketStatus.DISPATCHED.value)
        self.assertEqual(decided.decision["officer"], "测试值班员")

    def test_actor_silence_audition_and_cancel(self):
        wav = os.path.join(self.tmp, "mic-1.wav")
        # voice - quiet gap - voice
        n = int(1.6 * SR)
        frames = array.array("h", [0]) * n
        for i in range(n):
            t = i / SR
            if 0.6 <= t < 1.2:
                v = 0.004 * math.sin(2 * math.pi * 200 * t)
            else:
                v = 0.3 * math.sin(2 * math.pi * 160 * t)
            frames[i] = int(max(-1, min(1, v)) * 32767)
        wavio.write_wav(wav, frames.tobytes(), SR, 1)
        book = TicketBook("STUDIO-R2", prefix="STUDIO-R2")
        ticket, _ = book.open_ticket(
            "k-sil", "mic-1", "panel-r2", "actor_silence", channel=0,
            lost_at=0.6, suggested_class="actor_silence", source_files=[wav])
        aud = DutyOfficer(book).review(ticket.ticket_id, before_s=0.6, after_s=0.6)
        self.assertEqual(aud.verdict_hint, "actor_silence")
        decided = DutyOfficer(book).decide(ticket.ticket_id, "cancel", audition=False)
        self.assertEqual(decided.status, TicketStatus.CANCELLED.value)


class TinyBlindCorpusTests(unittest.TestCase):
    """Generate the exact 3-family layout at n_each=1 and exercise it."""

    root: str
    index: dict

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vb-studio-blind-test-")
        cls.root = os.path.join(cls.tmp, "blind")
        generate_blind_case(cls.root, n_each=1, duration_s=2.0, seed=20261208)
        with open(os.path.join(cls.root, "blind_index.json"), encoding="utf-8") as fh:
            cls.index = json.load(fh)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_corpus_shape_12_family_contract_at_small_scale(self):
        specs = self.index["segments"]
        self.assertEqual(len(specs), 3)
        self.assertEqual({s["cls"] for s in specs},
                         {"present_silence", "unplug", "late_track"})
        for spec in specs:
            if spec["cls"] != "late_track":
                self.assertTrue(os.path.isdir(spec["dir"]))
                self.assertTrue(os.path.exists(os.path.join(spec["dir"], "case.json")))
                self.assertTrue(os.path.exists(os.path.join(spec["dir"], "presence.jsonl")))
                self.assertEqual(len([f for f in os.listdir(os.path.join(spec["dir"], "audio"))
                                     if f.endswith(".wav")]), 8)
        self.assertTrue(os.path.isdir(os.path.join(self.root, "multi", "studio_A")))
        self.assertTrue(os.path.isdir(os.path.join(self.root, "multi", "studio_B")))

    def test_full_evaluation_all_families_pass(self):
        report = run_blind_evaluation(root=self.root, n_each=1, run_gates_flag=False)
        self.assertEqual(len(report.outcomes), 3)
        for outcome in report.outcomes:
            self.assertTrue(outcome.ok, f"{outcome.segment_id}: {outcome.detail}")
        self.assertTrue(report.isolation_ok, report.isolation_detail)
        unplug = next(o for o in report.outcomes if o.cls == "unplug")
        self.assertIsNotNone(unplug.matched_ticket)
        self.assertLessEqual(abs(unplug.observed_time - unplug.expected_time), 0.25)

    def test_isolation_ledger_immutable_when_other_studios_closed(self):
        multi = os.path.join(self.root, "multi")
        ok, detail = evaluate_isolation(self.root)
        self.assertTrue(ok, detail)

        system = StudioSystem()
        system.load_root(multi)
        self.assertEqual(set(system.studios), {"A", "B"})
        system.scan_all()
        before_a = system.ledger_snapshot("A")
        closed = system.close_other_studios_tracks("A")
        after_a = system.ledger_snapshot("A")
        self.assertEqual(before_a, after_a)
        self.assertIn("B", closed)
        for dev in closed["B"]:
            self.assertEqual(system.studios["B"].panel.devices[dev].state, "closed")
        a_loss = [t for t in system.studios["A"].book.tickets.values()
                  if t.kind == "mic_disconnect"]
        self.assertTrue(a_loss)
        self.assertAlmostEqual(a_loss[0].lost_at, 0.9, delta=0.25)

    def test_stateful_late_arrival_cli_clears_false_alarm(self):
        late = next(s for s in self.index["segments"] if s["cls"] == "late_track")
        state = os.path.join(self.tmp, "state.json")
        report_json = os.path.join(self.tmp, "run-report.json")
        buf = __import__("io").StringIO()
        with contextlib.redirect_stdout(buf):
            rc = studio_cli.main([
                "run", "--case-dir", late["initial_dir"], "--state", state,
                "--out", report_json,
            ])
        self.assertEqual(rc, 0, buf.getvalue()[-2000:])
        self.assertTrue(os.path.exists(state))

        with contextlib.redirect_stdout(__import__("io").StringIO()):
            rc = studio_cli.main([
                "arrive", "--state", state, "--studio", late["studio_id"],
                "--device", late["device_id"], "--wav", late["target_wav"],
            ])
        self.assertEqual(rc, 0)

        system = StudioSystem.load_state(state)
        rt = system.studios[late["studio_id"]]
        dev_tickets = [t for t in rt.book.tickets.values()
                       if t.device_id == late["device_id"]]
        self.assertTrue(dev_tickets)
        self.assertTrue(any(t.status == TicketStatus.CLEARED.value for t in dev_tickets),
                        [t.status for t in dev_tickets])
        self.assertFalse(any(t.status == TicketStatus.DISPATCHED.value for t in dev_tickets))

    def test_cli_panel_and_tickets_smoke(self):
        silence = next(s for s in self.index["segments"] if s["cls"] == "present_silence")
        buf = __import__("io").StringIO()
        with contextlib.redirect_stdout(buf):
            rc = studio_cli.main(["panel", "--case-dir", silence["dir"]])
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn("STUDIO-00", text)
        self.assertIn("mic-", text)

        buf2 = __import__("io").StringIO()
        with contextlib.redirect_stdout(buf2):
            rc = toplevel_main(["studio", "tickets", "--case-dir", silence["dir"]])
        self.assertEqual(rc, 0)
        self.assertIn("台账汇总", buf2.getvalue())

    def test_http_panel_api_and_decide(self):
        unplug = next(s for s in self.index["segments"] if s["cls"] == "unplug")
        system = StudioSystem()
        rt = system.load_case(unplug["dir"])
        rt.scan()
        target = next(
            t for t in rt.book.tickets.values()
            if t.device_id == unplug["device_id"] and t.kind == "mic_disconnect"
        )
        httpd = serve(system, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            with urllib.request.urlopen(base + "/", timeout=10) as resp:
                html = resp.read().decode("utf-8")
                self.assertEqual(resp.status, 200)
                self.assertIn("检修单面板", html)
            with urllib.request.urlopen(base + "/api/state", timeout=10) as resp:
                state = json.loads(resp.read().decode("utf-8"))
                self.assertIn(rt.studio_id, state["studios"])
            req = urllib.request.Request(
                base + f"/api/tickets/{target.ticket_id}/decide",
                data=json.dumps({"action": "dispatch", "officer": "HTTP值班员"}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(body["ok"])
                self.assertEqual(body["status"], "dispatched")
            with urllib.request.urlopen(
                base + f"/api/audition/{target.ticket_id}?before=0.5&after=0.5", timeout=20
            ) as resp:
                clip = resp.read()
                self.assertEqual(resp.headers["Content-Type"], "audio/wav")
                self.assertGreater(len(clip), 1000)
        finally:
            httpd.shutdown()
            httpd.server_close()


class ResourceGateTests(unittest.TestCase):
    def test_latency_benchmark_far_under_350ms(self):
        lat = latency_benchmark(ticks=60)
        self.assertLess(lat["max_tick_ms"], 350.0)
        self.assertLess(lat["max_detect_to_panel_ms"], 350.0)
        self.assertLess(lat["panel_max_latency_ms"], 350.0)

    def test_memory_stress_bounded(self):
        mem = memory_stress(minutes=0.1)
        self.assertEqual(mem["blocks"], 300 * 8)
        self.assertLessEqual(mem["delta_mib"], 80.0)

    def test_full_gate_report_passes(self):
        report = run_gates()
        self.assertTrue(report.passed, f"lat={report.latency_max_ms} mem={report.memory_delta_mib}")
        self.assertLessEqual(report.latency_max_ms, 350.0)
        self.assertLessEqual(report.memory_delta_mib, 80.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
