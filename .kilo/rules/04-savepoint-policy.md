# 04 — Savepoint policy

A savepoint is a verified, reproducible state of the project. It
combines:

1. A git commit with a message naming the savepoint.
2. An annotated git tag `sp-NN-<slug>`.
3. A file `savepoints/sp-NN-<slug>.md` with the exhaustive description.
4. An updated `STATE.md`.

## Savepoint file format
Every `savepoints/sp-NN-<slug>.md` MUST contain:

- Savepoint name and git tag.
- Date (ISO 8601) and author (agent name).
- Iteration number.
- What was done (bullet list).
- Artifacts created (file paths).
- Checks passed (list of tests + their status).
- Metrics (if applicable).
- Known issues / TODO for next iteration.
- Git commit hash.
- Rollback command.

## Mandatory procedure at iteration close
1. All iteration checks pass locally.
2. `git add -A && git commit -m "iter-N: <slug> — <one-line summary>"`
3. `git tag -a sp-NN-<slug> -m "Savepoint iter-N: <slug>"`
4. Write `savepoints/sp-NN-<slug>.md` using the template.
5. Update `STATE.md`.
6. Commit the savepoint file and `STATE.md` as a second commit,
   message: `savepoint sp-NN-<slug>`.
7. Stop and report to the user. Propose (but do not run) the next
   iteration command.

## Rollback
Run `/rollback-to sp-NN-<slug>`. The command MUST:
1. `git reset --hard sp-NN-<slug>`
2. `git checkout sp-NN-<slug> -- STATE.md`
3. Report to the user which savepoint is now current.

## Prohibitions
- No iteration may end without a tag and savepoint file.
- No starting iteration N+1 in the same session as iteration N.
- No amending or rewriting savepoint commits.
