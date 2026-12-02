# GYSTC

Get Your Shit Together, Claude — persistent long-term memory via MCP.

See `INSTALL.html` for the full installation guide.

## Outdated notes

`brain_store(..., supersedes=["02 Projects/Old plan.md"])` writes a line into the new note:

```
Supersedes: [[02 Projects/Old plan]]
```

From then on `brain_retrieve` puts the new note right before the old one and marks the old one with
`superseded_by`. The old file is not edited. `contradicts` works the same way, shows on both notes
and leaves the order alone. You can also type such a line into the file yourself. In text passed to
`brain_store` it becomes a quote and counts for nothing, because that text may come from anywhere.
When a new note's title is close to an older one, `brain_store` names the older note as a reminder.

## Measure the search

Write down questions you would really ask, with the note each one should find, and put the file
into `~/.gystc/eval` (real questions name real projects, so keep it out of any repository):

```json
[{"q": "Why did we move the backups?", "expect": ["backup-move"]}]
```

```
python -m brain_mcp eval questions.json --save before.json
python -m brain_mcp eval questions.json --baseline before.json
```

`expect` is a part of the note's path. The report shows how many expected notes came first, in the
top 3, 5 and 10, and the mean reciprocal rank. With `--baseline` it lists every question that
changed and exits with 1 if more notes were lost than found.

## Windows / SmartScreen

The Windows release binary is unsigned, so SmartScreen will show "Windows protected your PC"
when you run it. This is expected — click **More info** → **Run anyway**.

To verify the download hasn't been tampered with, check its hash against `SHA256SUMS.txt`
from the same release:

```powershell
Get-FileHash <datei> -Algorithm SHA256
```

Compare the resulting hash against the matching line in `SHA256SUMS.txt`.
