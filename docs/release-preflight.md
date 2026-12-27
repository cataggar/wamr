# Release preflight

The `Release` workflow supports two paths through the same build,
packaging, smoke, checksum, and provenance jobs:

| Trigger | Result |
|---|---|
| Manual `workflow_dispatch` with a version | Retained artifacts and evidence only; no tag or GitHub release |
| Push of a `v*` tag | A draft release with the verified archives, for review before publishing |

After a successful local release-mode build, dispatch the preflight from the
intended candidate branch:

```sh
gh workflow run release.yml --ref <candidate-branch> -f version=1.0.0-beta.1
```

Record the run's exact `headSha`, not just the branch name. Each job checks out
that event revision, and the inventory binds the archives, verification reports,
source tarball, and release notes to it. A later candidate commit requires a new
preflight; a preflight attestation is not a substitute for tag-release provenance.

## Artifact gates

The release matrix retains all nine existing targets. Every binary archive must
contain exactly `zamr`, `zamrc`, `LICENSE`, and `README.md` in the expected layout.
The verifier checks ELF64, Mach-O64, or PE32+ machine identities, executable
permissions where applicable, and documentation contents. CRLF/LF differences in
packaged documentation are allowed; binary hashes always describe the exact bytes.
Windows ZIP separators are normalized before applying the same member whitelist
on every host; traversal and duplicate normalized names remain errors.
Machine-header checks do not establish a libc deployment floor.

The verifier extracts only the expected regular files into a fresh directory.
On a matching supported native host it runs the **packaged** tools, checks both
version commands, compiles and executes the no-op fixture, and requires the exact
119-byte output of the unsigned division/remainder/decimal regression.
Linux x64/ARM64 and Windows x64 must execute these paths. Other
host/target mismatches are explicitly recorded as not executed; successful
cross-compilation is not runtime acceptance. Linux-musl x64 also executes when
built on a matching Linux x64 host.

Both macOS archives are cross-compiled on Linux, because GitHub often has no
macOS runner available. The workflow never runs them: run the macOS ARM64
archive on a Mac before publishing. The Windows programs are not signed.

The source tarball's Git PAX commit and selected source files must agree with the
candidate checkout.

## Retained evidence and publication

Platform/source bundles are retained for seven days. The smaller `release-evidence`
artifact is retained for thirty days and includes per-platform reports,
`release-manifest.json`, `SHA256SUMS`, release notes, and the attestation bundle.
The manifest records actual archive/member hashes and native coverage.
Checksums cover all release payloads and the manifest; provenance also attests the
checksums themselves. Download only the evidence unless binary replay is needed.

The release text is `docs/releases/v<version>.md` when that file exists.
Otherwise the release only has installation instructions.
The manifest retains its existing `pep440` version field for compatibility.

Review the exact-candidate CI, artifact evidence, and any unexecuted platforms
before authorizing publication. A preflight never creates a tag or release.
A tag push creates a draft that contains only the archives. Check its notes,
files and attestations, then publish it by hand.
