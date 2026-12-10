# Contributions — Team Business

AI tools assisted with code development, experiment execution, analysis and
report drafting, as disclosed in the report. Each member below describes, in
their own words and in their own commit, the work they actually did. Every
member is responsible for understanding and explaining the complete pipeline.


## Saidamirkhon Yusupov

- What I did: uploaded the project to GitHub in four commits (setup, source code, results, report and docs), invited my teammates and the teaching team, and managed the LMS submission.
- What I verified: ran the full unit test suite on my own computer (18 tests passed). The output is saved in `docs/verification/saidamirkhon_yusupov.txt`.
- Parts of the pipeline I studied most closely: how features are built only from the current and earlier rows, and the tests that check this (`src/prepare.py`, `tests/test_causality.py`).
- Extra analysis: added (written with AI help) and ran `scripts/results_table.py` (ranked validation table in `docs/results_summary.md`) and started `docs/extra_analyses.md`.

## Aro Dana

- What I did: added scripts/check_test_score.py (written with AI help), which recomputes the final test Log Loss and accuracy from the saved predictions. My first version had a pasting error that I found and fixed in a later commit. I also reran the saved final model on the test prefixes without labels and compared its predictions with the saved ones.
- What I verified: both results are saved in docs/verification/aro_dana.txt. The test score matched (1.4540, accuracy 0.5567) and the maximum probability difference on the rerun was about 5e-07.
- Parts of the pipeline I studied most closely: how Log Loss is computed, how predictions are matched to labels by sequence_id, and the label-free prediction path in src/predict.py.
- Extra analysis: added (written with AI help) and ran scripts/validation_by_length.py (validation loss by prefix length) and described the result in docs/extra_analyses.md.
