---
description: Roll back to a savepoint tag
---

1. List all savepoint tags: `git tag -l "sp-*"`.
2. Ask the user which tag to roll back to.
3. `git reset --hard <tag>`
4. `git checkout <tag> -- STATE.md`
5. Report which savepoint is now current.
6. Stop.
