# Release verification

Run `python -B -m unittest discover -s tests -p "test_release*.py"` to
exercise offline checks. No GitHub write token or real tag is needed.

## Release Publisher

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
retrying. Stop for missing, ambiguous, immutable, draft or prerelease repair
targets. Back up all five assets and verify their checksums before explicitly
authorizing a repair. GitHub CLI's [upload with --clobber](https://cli.github.com/manual/gh_release_upload)
removes each old asset before uploading its replacement. This operation is
not atomic. A failure can leave an incomplete set, so check each published
file against the new manifest and verify provenance after every write.
