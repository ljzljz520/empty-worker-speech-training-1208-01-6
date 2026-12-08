"""Headless entry points used to verify every requirement without a display."""

from __future__ import annotations

import argparse

from . import audio
from .corpus import build_corpus, corpus_fingerprint, plan_batches, valid_count_for_remainder
from .orchestrator import Orchestrator, SeatConfig
from .trainer import run as train_run

TOLERANCE = 0.0001


def _data_dir(args) -> str:
    return args.data_dir


def cmd_corpus(args) -> int:
    corpus = build_corpus(_data_dir(args))
    print(f"corpus: {len(corpus)} utterances, fingerprint={corpus_fingerprint(corpus)}")
    for r in range(1, 8):
        n = valid_count_for_remainder(r)
        print(f"  remainder={r}: n_valid={n}, batches={plan_batches(n)}")
    return 0


def cmd_train(args) -> int:
    corpus = build_corpus(_data_dir(args))
    n = valid_count_for_remainder(args.remainder)
    res = train_run(corpus, args.remainder, n, args.epochs)
    print(
        f"remainder={args.remainder} n_valid={n} steps={res.steps} "
        f"max_abs_diff_vs_ref={res.max_abs_diff_vs_ref:.3e}"
    )
    print(
        f"last utt idx={res.last_utt_index} label={res.last_utt_label} "
        f"pred={res.last_pred} wav={res.last_wav}"
    )
    ok = res.max_abs_diff_vs_ref <= TOLERANCE
    print("PARAM CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_sweep(args) -> int:
    corpus = build_corpus(_data_dir(args))
    worst = 0.0
    print("rem | n_valid | steps | max|delta vs reference| | check")
    for r in range(1, 8):
        n = valid_count_for_remainder(r)
        res = train_run(corpus, r, n, args.epochs)
        worst = max(worst, res.max_abs_diff_vs_ref)
        ok = res.max_abs_diff_vs_ref <= TOLERANCE
        print(
            f"{r:3d} | {n:7d} | {res.steps:5d} | {res.max_abs_diff_vs_ref:.6e} | "
            f"{'PASS' if ok else 'FAIL'}"
        )
    print(f"worst difference across 1..7: {worst:.3e} (limit {TOLERANCE})")
    return 0 if worst <= TOLERANCE else 1


def cmd_empty(args) -> int:
    orch = Orchestrator(_data_dir(args))
    with orch:
        before = list(orch.cumulative_steps)
        gr = orch.run_group(0, (SeatConfig(None), SeatConfig(None)))
        after = gr.cumulative_steps
    print(f"steps before={before} after={after}")
    ok = before == after == [0, 0] and all(s.steps == 0 for s in gr.seats)
    print("EMPTY-SEAT CHECK:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_stress(args) -> int:
    orch = Orchestrator(_data_dir(args))
    with orch:
        summary = orch.stress(groups=args.groups, epochs=args.epochs)
    print(f"groups={summary.groups} elapsed={summary.elapsed_s:.2f}s")
    print(
        f"max inter-group pause={summary.max_pause_ms:.2f} ms "
        f"(budget 800 ms, over-budget="
        f"{sum(1 for p in summary.pauses_ms if p >= 800.0)})"
    )
    print(f"max parameter diff vs reference={summary.max_param_diff:.3e}")
    print(f"final cumulative steps={summary.final_cumulative_steps}")
    print(
        "both-empty group preserved steps:",
        summary.empty_group_steps_unchanged,
    )
    print(
        f"final utterance playable: {summary.wav_playable_after} "
        f"({summary.last_wav})"
    )
    checks = [
        summary.max_pause_ms < 800.0,
        summary.max_param_diff <= TOLERANCE,
        summary.empty_group_steps_unchanged,
        summary.wav_playable_after,
    ]
    print("STRESS CHECK:", "PASS" if all(checks) else "FAIL")
    return 0 if all(checks) else 1


def cmd_play(args) -> int:
    backend = audio.play(args.wav, simulated=args.simulated)
    print(f"played {args.wav} via {backend}")
    return 0


def cmd_gui(args) -> int:
    from . import gui

    return gui.main(_data_dir(args))


def cmd_studio(args) -> int:
    from .studio.cli import main as studio_main

    studio_args = list(getattr(args, "studio_args", []) or [])
    if studio_args and studio_args[0] == "--":
        studio_args = studio_args[1:]
    return studio_main(studio_args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voicebatch", description=__doc__)
    p.add_argument("--data-dir", default="./voice_data")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("corpus", help="build/inspect the ordered corpus").set_defaults(
        func=cmd_corpus
    )

    t = sub.add_parser("train", help="single remainder run in one process")
    t.add_argument("remainder", type=int, choices=range(1, 8))
    t.add_argument("--epochs", type=int, default=2)
    t.set_defaults(func=cmd_train)

    s = sub.add_parser("sweep", help="train remainder 1..7 and check parameters")
    s.add_argument("--epochs", type=int, default=2)
    s.set_defaults(func=cmd_sweep)

    sub.add_parser("empty", help="both seats empty: steps must not move").set_defaults(
        func=cmd_empty
    )

    st = sub.add_parser("stress", help="50 back-to-back groups on two processes")
    st.add_argument("--groups", type=int, default=50)
    st.add_argument("--epochs", type=int, default=2)
    st.set_defaults(func=cmd_stress)

    pl = sub.add_parser("play", help="play a wav (stdlib fallback if no device)")
    pl.add_argument("wav")
    pl.add_argument("--simulated", action="store_true")
    pl.set_defaults(func=cmd_play)

    sub.add_parser("gui", help="launch the batch viewer window").set_defaults(
        func=cmd_gui
    )

    st = sub.add_parser(
        "studio",
        help="录音棚检修单系统：盲测/扫描/试听/派修撤单/面板/门禁（参数原样转发）",
    )
    st.add_argument("studio_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    st.set_defaults(func=cmd_studio)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
