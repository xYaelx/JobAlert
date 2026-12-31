# Export `--output PATH` flag — plan

Let `export_messages.py` write to an explicit path so evaluation exports never touch the
labeled `jobs_messages.csv` in the repo. Test-first (test → watch it fail → implement).

Scope: CLI parsing in `export_messages.main()` only. Export logic (`fetch_rows`, `write_csv`),
config import and the Telegram session lookup stay unchanged.

1. Tests in `tests/test_export_messages.py` (temporary folders, fake client, no Telegram):
   - default: `main([])` with no `--output` writes `jobs_messages.csv` in the working folder;
   - explicit: `main(["--output", PATH])` writes PATH and does not create `jobs_messages.csv`;
   - existing PATH without `--force` exits with the "already exists … --force" message, leaves
     the file byte-for-byte unchanged and never creates a client.
2. Implement: `--output PATH` (default `None`); the target is `--output` when given, otherwise the
   existing `output_path` argument (default `jobs_messages.csv`). The existing-file check and
   `--force` apply to that target. `--force` help text names the chosen file generically.
3. Run `tests/test_export_messages.py` (conftest blocks `.env`, network and repo-relative paths).
