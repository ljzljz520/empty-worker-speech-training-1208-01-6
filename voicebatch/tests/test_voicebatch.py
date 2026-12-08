import os
import shutil
import tempfile
import unittest

from voicebatch import audio
from voicebatch.corpus import build_corpus, plan_batches, valid_count_for_remainder
from voicebatch.orchestrator import Orchestrator, SeatConfig
from voicebatch.trainer import run as train_run

TOLERANCE = 0.0001


class CorpusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vb-corpus-")
        self.dir_a = os.path.join(self.tmp, "a")
        self.dir_b = os.path.join(self.tmp, "b")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_remainders_1_to_7_produce_expected_tail(self):
        corpus = build_corpus(self.dir_a)
        self.assertEqual(len(corpus), 72)
        for r in range(1, 8):
            n = valid_count_for_remainder(r)
            sizes = plan_batches(n)
            self.assertEqual(sizes[-1], r)
            self.assertTrue(all(s == 8 for s in sizes[:-1]))
            self.assertLessEqual(n, len(corpus))

    def test_same_ordered_corpus_across_builds_and_dirs(self):
        c1 = build_corpus(self.dir_a)
        c2 = build_corpus(self.dir_a)  # reuse existing WAVs
        c3 = build_corpus(self.dir_b)  # freshly generated WAVs
        for a, b, c in zip(c1, c2, c3):
            self.assertEqual(a.index, b.index)
            self.assertEqual(a.index, c.index)
            self.assertEqual(a.label, c.label)
            self.assertEqual(a.features, c.features)

    def test_wavs_exist_and_decode(self):
        corpus = build_corpus(self.dir_a)
        for u in corpus:
            self.assertTrue(os.path.exists(u.wav_path))
            self.assertTrue(audio.is_playable(u.wav_path))


class ParameterParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vb-parity-")
        cls.corpus = build_corpus(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_every_remainder_matches_reference_within_tolerance(self):
        worst = 0.0
        for r in range(1, 8):
            n = valid_count_for_remainder(r)
            res = train_run(self.corpus, r, n)
            self.assertEqual(res.n_valid, n)
            self.assertGreater(res.steps, 0)
            self.assertLessEqual(
                res.max_abs_diff_vs_ref,
                TOLERANCE,
                msg=f"remainder {r} exceeded tolerance",
            )
            worst = max(worst, res.max_abs_diff_vs_ref)
        # Exact match expected since masked mean and reference mean are the same
        # floating-point operations on the same valid utterances.
        self.assertEqual(worst, 0.0)

    def test_deterministic_results(self):
        n = valid_count_for_remainder(3)
        r1 = train_run(self.corpus, 3, n)
        r2 = train_run(self.corpus, 3, n)
        self.assertEqual(r1.parameters, r2.parameters)
        self.assertEqual(r1.last_pred, r2.last_pred)

    def test_empty_run_does_not_step(self):
        res = train_run(self.corpus, None, 0)
        self.assertEqual(res.steps, 0)
        self.assertEqual(res.n_valid, 0)
        self.assertEqual(res.last_wav, "")


class OrchestratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="vb-orch-")
        build_corpus(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_both_empty_keeps_step_numbers(self):
        with Orchestrator(self.tmp) as orch:
            gr1 = orch.run_group(0, (SeatConfig(2), SeatConfig(5)))
            frozen = list(orch.cumulative_steps)
            self.assertGreater(sum(frozen), 0)
            gr2 = orch.run_group(1, (SeatConfig(None), SeatConfig(None)))
            self.assertEqual(gr2.cumulative_steps, frozen)
            self.assertTrue(all(s.steps == 0 for s in gr2.seats))
            # A mixed group only advances the non-empty seat.
            gr3 = orch.run_group(2, (SeatConfig(None), SeatConfig(1)))
            self.assertEqual(gr3.cumulative_steps[0], frozen[0])
            self.assertGreater(gr3.cumulative_steps[1], frozen[1])

    def test_stress_50_groups_pause_tolerance_and_playback(self):
        with Orchestrator(self.tmp) as orch:
            summary = orch.stress(groups=50)
        self.assertEqual(summary.groups, 50)
        self.assertLess(summary.max_pause_ms, 800.0)
        self.assertLessEqual(summary.max_param_diff, TOLERANCE)
        self.assertTrue(summary.empty_group_steps_unchanged)
        self.assertTrue(summary.wav_playable_after)
        # The recording must actually play (stdlib decode fallback in CI).
        backend = audio.play(summary.last_wav, simulated=True)
        self.assertIn(backend, {"stdlib-simulated", "aplay", "paplay", "ffplay", "play", "afplay"})

    def test_all_remainders_seen_in_stress_plan(self):
        seen = set()
        for i in range(50):
            for cfg in Orchestrator._stress_config(i):
                if cfg.remainder is not None:
                    seen.add(cfg.remainder)
        self.assertEqual(seen, set(range(1, 8)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
