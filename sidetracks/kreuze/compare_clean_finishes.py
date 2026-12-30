"""Paired-bootstrap comparison of clean-finished runs on Tatoeba Dutch-Gronings.

Translates the full Tatoeba nld-gos validation split with epoch 1 (standard
one-pass finish) and epoch 2 (each clean pair once per direction, issue #37)
of every given clean-finish run, then reports seed-averaged BLEU/chrF and
paired-bootstrap confidence intervals for the differences between groups.

Example
-------
::

    uv run python sidetracks/kreuze/compare_clean_finishes.py \\
        --group 5lang 'checkpoints/*-spa-kreuze-phase2b-clean-*-202612*' \\
        --group +fra 'checkpoints/*-fra-kreuze-phase2b-clean-*-202612*'

Only compare runs trained with the stable hash hold-out (December 2026 on):
older runs used a different Tatoeba split, so their training data may contain
today's validation sentences. Bootstrap intervals cover validation-set noise;
the per-seed scores show training-seed noise.
"""

import argparse
import glob
import itertools
import json
import os
from pathlib import Path

import numpy as np
from sacrebleu import corpus_bleu, corpus_chrf

REPO_ROOT = Path(__file__).resolve().parents[2]
os.chdir(REPO_ROOT)

from nllb_try.config import RunConfig
from nllb_try.corpus import main_corpus
from nllb_try.evaluate import translate
from nllb_try.tokenizer_and_model_setup import cleanup, setup_model_and_tokenizer

DIRECTIONS = {"nld>gos": ("nld_Latn", "gos_Latn"), "gos>nld": ("gos_Latn", "nld_Latn")}


def load_validation(tatoeba_path: str) -> dict[str, list[str]]:
    cfg = RunConfig(
        source_langs_tatoeba=("nld", "gos"),
        source_langs_nllb=("nld_Latn", "gos_Latn"),
        tatoeba_path=tatoeba_path,
    )
    corpus = main_corpus(cfg.source_langs_tatoeba, cfg.source_langs_nllb, cfg=cfg)[0]
    return {
        "nld_Latn": corpus.df_validate["source_sentence"].tolist(),
        "gos_Latn": corpus.df_validate["target_sentence"].tolist(),
    }


def translate_checkpoint(path: Path, val: dict[str, list[str]], batch_size: int):
    cache = path / "tatoeba_nld_gos_validation_hyps.json"
    if cache.is_file():
        return json.loads(cache.read_text())
    model, tokenizer = setup_model_and_tokenizer(str(path), new_lang="gos_Latn")
    hyps = {}
    for direction, (src, tgt) in DIRECTIONS.items():
        texts = val[src]
        hyps[direction] = [
            line
            for i in range(0, len(texts), batch_size)
            for line in translate(texts[i : i + batch_size], src, tgt, model, tokenizer)
        ]
    del model
    cleanup()
    cache.write_text(json.dumps(hyps, ensure_ascii=False))
    return hyps


def bootstrap_diff(hyps_a, hyps_b, refs, n_samples, rng) -> tuple[float, float, float]:
    """Paired bootstrap of mean BLEU(b) - mean BLEU(a) over the runs in each list."""
    n = len(refs)
    diffs = []
    for _ in range(n_samples):
        ix = rng.integers(0, n, n)
        r = [[refs[i] for i in ix]]
        score = lambda runs: np.mean([corpus_bleu([h[i] for i in ix], r).score for h in runs])
        diffs.append(score(hyps_b) - score(hyps_a))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return lo, hi, float(np.mean(np.array(diffs) < 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs=2, action="append", metavar=("NAME", "GLOB"), required=True)
    parser.add_argument("--tatoeba-path", default="data/tatoeba")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    val = load_validation(args.tatoeba_path)
    arms: dict[str, dict[str, list[str]]] = {}
    for name, pattern in args.group:
        runs = sorted(p for p in glob.glob(pattern) if Path(p, "checkpoints", "epoch2").is_dir())
        if not runs:
            raise FileNotFoundError(f"No finished clean runs match {pattern}")
        print(f"{name}: {len(runs)} run(s)")
        for epoch in (1, 2):
            arms[f"{name} e{epoch}"] = [
                translate_checkpoint(Path(r, "checkpoints", f"epoch{epoch}"), val, args.batch_size)
                for r in runs
            ]

    rng = np.random.default_rng(0)
    for direction, (src, tgt) in DIRECTIONS.items():
        refs = val[tgt]
        print(f"\n{direction} ({len(refs)} pairs), mean over seeds [per-seed BLEU]")
        for arm, runs in arms.items():
            bleus = [corpus_bleu(h[direction], [refs]).score for h in runs]
            chrfs = [corpus_chrf(h[direction], [refs]).score for h in runs]
            per_seed = ", ".join(f"{b:.2f}" for b in bleus)
            print(f"  {arm:14s} BLEU {np.mean(bleus):6.2f}  chrF {np.mean(chrfs):6.2f}  [{per_seed}]")
        for a, b in itertools.combinations(arms, 2):
            ha = [h[direction] for h in arms[a]]
            hb = [h[direction] for h in arms[b]]
            delta = np.mean([corpus_bleu(h, [refs]).score for h in hb]) - np.mean(
                [corpus_bleu(h, [refs]).score for h in ha]
            )
            lo, hi, p_worse = bootstrap_diff(ha, hb, refs, args.bootstrap, rng)
            print(f"  {b} - {a}: {delta:+.2f} BLEU, 95% CI [{lo:+.2f}, {hi:+.2f}], P(<0)={p_worse:.2f}")


if __name__ == "__main__":
    main()
