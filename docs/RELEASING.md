# Release verification

Run `python -B -m unittest discover -s tests -p "test_release*.py"` to
exercise offline checks. No GitHub write token or real tag is needed.

## Release Publisher

> [!WARNING]
> **Never run or rerun Release Publisher on a legacy ref to verify it.**
> GitHub executes the [workflow from the selected ref](https://docs.github.com/en/actions/concepts/workflows-and-actions/workflows).
> In particular, `v14.6.0` has no `verify` mode. Leaving `release_tag` empty
> on that tag can publish and overwrite assets. A newer default branch cannot
> change that behavior. A rerun also uses the original revision.

The table applies only to refs containing this reviewed publisher. Before
dispatching, use a clean trusted checkout of the publisher, confirm `origin`
is the intended repository and fetch the selected ref. For example, to
inspect `main` without starting Actions, run:

```sh
python -B scripts/release/preflight.py --check-ref refs/heads/main
```

For a tag, use its full `refs/tags/…` name. This read-only check resolves
the remote ref and compares the workflow, collector and release scripts
against the trusted checkout without running code from the selected ref.
Stop on missing objects or differences. Also confirm the printed commit
matches the reviewed source and the protected ref has not moved. For an
older version, inspect the existing assets and checksums locally or build
in an isolated checkout without publication credentials. Do not dispatch
the historical workflow.

| Event | Workflow ref | Mode | Confirmation | Result |
| --- | --- | --- | --- | --- |
| Manual | Branch or matching tag | `verify` (default) | Leave `release_tag` empty | Build both platforms, run the two release audit profiles, collect the four packages and preview checksums. No publication or attestation. |
| Tag push | `vMAJOR.MINOR.PATCH` | Automatic | Pushing the tag requests publication | Create a **new public release** only. |
| Manual | Existing matching tag | `publish` | Repeat that exact tag | Retry a new publication if no release exists. |
| Manual | Existing matching tag | `repair` | Repeat that exact tag | Replace the four assets and then the checksum file on a mutable, published stable release. Preserve the description. |

The ref selects the workflow and the source. Typing a tag while running on
a branch cannot redirect a build. Use a protected tag pointing to the exact
reviewed commit. The tag, version macros, checked-out commit and built CLI
must agree. The publisher resolves annotated and lightweight tags and
checks the remote ref again before attestation and upload. Only the publish
job receives write permissions. Never move a release tag during a run.

Inspect the two audit artifacts and four archives from **the same run**.
Match `SHA256SUMS.txt` against those four files. Re-run the complete workflow
after changing build inputs. A fresh run can produce different archive bytes.
A preview does not authorize publication or establish real GPU coverage.

If creation fails, inspect GitHub for drafts or a partial release before
retrying. Before authorizing a repair, back up the assets and verify their
checksums. Preflight pins the numeric Release ID. The publisher checks the
same ID before attestation and writing, even if someone recreates the
release for the same tag and commit. Repair requires explicit `false`
values for `draft`, `prerelease` and `immutable`. A missing or ambiguous
release or an unknown flag stops the job.

Repair uses the [release asset API](https://docs.github.com/en/rest/releases/assets).
It deletes only the original asset IDs with the five expected names,
uploads to the pinned release and checks the resulting inventory.
Packages are replaced one at a time, with `SHA256SUMS.txt` last. Unrelated
assets and release notes are left alone. Replacement is **not atomic**.
If any request fails, inspect the release before retrying. A file may
already have been removed. Verify each published file against the new
manifest and verify provenance after every write.
