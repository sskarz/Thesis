# Final thesis review before submission (2026-12-09)

Scope: CSULA thesis (`thesis/build_from_paper.py`, `thesis/main.tpl.tex`, generated `thesis/main.tex`). `paper/main.tex` is unchanged.

## Sync check (before any edit)
- GitHub `main` @ `d28df46` (PR #128) and Drive `Thesis_Sanskar_Thapa_CSULA (latest, Nov 5).pdf` (id `1T9y5lpmQd9BxbnJ4EaAMs8yNmByr5X2I`) were byte-identical (md5 `46cdb4b2…`).
- `build_from_paper.py` regenerated `thesis/main.tex` identically to the committed file.

## Placeholders
- Only two remain: the two committee-member lines on the approval page. Names are needed from Sanskar. The build check still requires exactly two placeholders, so it has to be changed when the names arrive.
- Acknowledgments stay commented out on purpose.

## Training chapter (Sanskar: "completely revamp it")
- Finding: the thesis stopped at the October runs (≤ 76) plus DPO. None of the November teacher–student work was included: Rounds 2–6, the data pipeline (501 tasks), the arm A/B screens, the registered G4 test, the G4 diagnostics, G4-B, the third data round, or the M6 stop.
- Sources: branch `thesis/training` (`docs/TRAINING_RESULTS_LOG.md` §§1–19, `docs/drafts/ch6_appA_distillation_draft.tex`, Round findings). G4-B: `~/thesis-backups/2026-11-12-g4b-session2/…/G4B_RESULT.json` (Mac; this result is in no git branch). Third round: `docs/v2/PREREGISTRATION.md` §§38–38b on the local branch `thesis/data-v2-v4b`. M6 stop: `docs/cleanup-2026-11-24` manifests.
- Chapter 6 now has the first effort (unchanged sections), then: A Larger Model as Teacher, Screening on the Teacher's Tasks, The 200-Task Tests, and What Training Did and Did Not Do. It adds two figures (`thesis/figures/src/make_training_figs.py`) and a new Appendix C with four tables.
- The abstract, contributions, Ch 3 (thinking mode, training pointer), Ch 7, Ch 8 conclusions and future work (harness adapters, Hugging Face blog 2026-11-06), and the glossary were all updated to match.
- Statistics wording: G4-B is reported as "no difference detected", never as equal. The registered G4 result is reported as "worse", with the thinking-mode confound and the non-independent repeats stated beside it.

## Accuracy fixes (Sanskar picked all four)
1. Error labels: the BFCL checker (`bfcl_eval` 2026.3.23, `multi_turn_checker.py`) checks each turn in the order empty, then state, then response. A missing state-changing call is therefore a state mismatch, and the engine vignette is relabelled. Under-call is now defined as "state matches but a reference result never appeared".
2. llama.cpp build: "build 8111" was replaced with what the DB records: `d344123fe` for every logged run, not logged for runs 42, 46 and 80–85, and b10894 for the teacher–student runs.
3. Statistics wording: "statistically level", "statistically indistinguishable" and "gaps smaller than that fall within run-to-run variation" were replaced. A non-equivalence sentence was added to Statistics.
4. Nits: Future Work now lists the failure labels for the compact-list runs and the direct comparison with JSON text, which Ch 5 points to. Table 5's single-call percentages now use one decimal.

## Build
- latexmk: 0 overfull boxes, 0 undefined references, 0 `??`, 61 pages, 24 fonts, all embedded, no Type 3.
- `make dist` was not run: Ghostscript ≥ 10.05 was not available in this environment. The PDF committed as `thesis/Thesis_CSULA_Format.pdf` is the latexmk output.

## Open, for Sanskar
- The two committee names.
- Confirm that the thinking mode was on for the runs before 82. The text claims it only for runs 82–85 and the Chapter 6 untuned runs.
- Optional: run `make dist` on the Mac for the full-font copy.

Reviewer: Claude (Cowork session).

## Style pass (Sanskar, 2026-12-09)
- Chapter 6 condensed and retitled "Training"; neutral section headings.
- Prose of every chapter, the abstract, and Appendices A and B rewritten for flow in the same style. Content, numbers, citations, cross-references and floats are unchanged. A script compared every chapter before and after: no number was added or changed, and the only numbers dropped belong to two removed repeat sentences ("These 71 and 72 of 200 are the same runs as …"). All figures and tables are byte-identical.
- Build change: the final chapter prose now lives in `thesis/restyle/<label>.tex`, and `apply_restyle()` swaps each file in after generation. Edits to `paper/main.tex` no longer reach the thesis chapter bodies; edit the restyle files instead.
