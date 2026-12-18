# Publication checklist (security)

Status on 18 December 2026: the code-side controls below are in place and
tested. Publishing still requires the owner actions in the open list; do not
push the old Git history or the working tree as they are.

## Automated public snapshot

A public repository is built from an explicit allowlist, not from the working
tree:

```bash
python -m scripts.publication_snapshot /path/to/new/snapshot
```

`scripts/publication_snapshot.py` copies only `scripts/`, `tests/`, `docs/`,
`.github/` and the top-level README, LICENSE, config, Makefile, Docker files
and `datasets_metadata.json`. `docs/` includes the safe aggregate results in
`docs/results/spatial_bins12/` (metrics, per-fold tables, parameters; no tile
IDs or coordinates). It never copies `data/`, `results/`, `notebooks/`,
`mlruns/`, `mlflow.db*`, `.env`, `secrets/`, `.venv/`, `refactor.patch` or
`.git/`. The audit then fails (exit code 1) if any copied text file matches a
credential pattern (OpenAI `sk-...`, GitHub/AWS/Google keys, private-key
block) or if a sensitive path is present. It prints no matched credential
value. The snapshot is created in a new (or empty) directory; CI runs the
same check.

Run on 18 December 2026: 58 files, 0 secret hits, 0 sensitive paths.

The snapshot has no input data: its README says so, and
`python main.py --skip-imagery` stops with `FileNotFoundError` explaining
where owners can restore the archive. Publicly only the synthetic tests and
the chart from the aggregated JSON run.

After the snapshot is built, create a **new repository** with a **fresh** Git
history and push only it. Do not simply change the visibility of the original
repository: its old history still contains the key.

```bash
cd /path/to/new/snapshot
git init
git add .
git commit -m "Archaeo-pipeline: corrected, reproducible research snapshot"
git remote add origin <new-repository-url>
git push -u origin main
```

## Credential exposure in the old Git history

The original 2025 repository history contains a live-looking OpenAI API key in
saved output of `notebooks/stg_3_1_visual_gpt_verification.ipynb`. At audit
time it was present in commits `7d8cc0a`, `726c087`, `7761077` and `dfc4019`.
The current working file does not contain the key, but deleting notebook
output does not remove it from Git objects. The snapshot builder excludes the
notebooks and copies no `.git`, so a fresh-history snapshot does not contain
it.

Open owner actions (not done by the repository):

1. Revoke the old OpenAI key in the OpenAI dashboard and review its usage.
   This must happen regardless of which repository is published.
2. Rotate the Google Earth Engine service-account key; its address is mentioned
   in the same old history. Confirm that no `secrets/` file was ever committed.
3. Publish the fresh-history snapshot (above) to a new repository; do not
   flip the original repository to public. If the old history must be
   preserved, rewrite **every** branch and tag with `git filter-repo` and a
   substitutions file, force-push, have collaborators re-clone, and search
   all reachable history again before publishing.

## Working-tree checks already done

- `.env`, `secrets/`, local data and run outputs are git-ignored;
  `.dockerignore` excludes them from the Docker build context.
- `.env` contains a live-looking OpenAI key and is outside every allowlist;
  the snapshot audit found no credential-like string in the copied files.
- Labels, downloads and prediction outputs are local artifacts: `data/`,
  `results/`, `notebooks/`, `mlflow.db*` and `mlruns/` are not part of the
  snapshot.
- The safe aggregated results (`docs/results/spatial_bins12/*.json`) are
  part of the snapshot; they contain no tile IDs, coordinates or per-candidate
  predictions.
- The detailed `docs/historical_artifacts.json` (88 historical paths and
  SHA-256 values) stays in the private working tree. The snapshot builder
  replaces it with a redacted summary (`artifact_count: 88` only), because
  historical candidate filenames encode LiDAR tile names that join to the
  source inventory and recover geographic bounds.
- `results/candidates_top500.csv`, `results/short_list.csv`,
  `results/predicted/` and the saved-output notebooks contain exact candidate
  coordinates or candidate imagery. They remain local-only and are excluded
  by `publication_snapshot.py` until their sensitivity review is done.
- The historical artifacts and their checksums stay in the local working
  tree; the hash test skips them when the local artifacts are absent.

## Data and location review

- Confirm licences for HydroRIVERS, GRIP4, SoilGrids, Natural Earth, the
  Sentinel-2 embedding dataset and the remaining source tables before
  publishing raw files or derived imagery.
- Do not publish exact coordinates of predicted candidates or candidate
  imagery until their archaeological sensitivity has been reviewed. The
  historical `results/` and notebooks already contain such material and are
  treated as sensitive.
- The previous audit found no evidence that the historical GPT answers are
  independent ground truth. Describe them as preliminary visual hypotheses.
