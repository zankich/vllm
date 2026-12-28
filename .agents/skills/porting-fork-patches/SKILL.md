---
name: porting-fork-patches
description: Port the fork's patch stack (the vX.Y.Zz branches) onto a new upstream vLLM release. Use when a new upstream release is out and the fork needs a new vX.Y.Zz branch, when mapping drift or deciding which fork commits upstream absorbed, when writing or reviewing a port plan, when resolving conflicts while applying the stack, when verifying or releasing a port, or when asked how a previous port was done.
---

# Porting the fork patch stack

Each upstream release gets a new fork branch `vX.Y.Zz`, cut from the release tag. Release tags sit on divergent branches, so the job is a port anchored on the merge-base, never a rebase. When the newest release does not contain the fork's current base, the port targets an upstream nightly commit instead, under a nightly-qualified branch name. The preconditions in `references/cut-and-map.md` say when. Every stage ends in gates. Do not start a stage until the previous stage's gates hold.

Read the reference for the stage you are in. Each ends with a gate list and one-line worked examples.

| Stage | Reference | Output |
| --- | --- | --- |
| 1. Cut and map | `references/cut-and-map.md` | Worktree at the release tag, drift map, one disposition per fork commit |
| 2. Plan and review | `references/plan-and-review.md` | Reviewed plan with a decision ledger, approved before execution |
| 3. Execute | `references/execution.md` | Branch of green commits, GPU-owed ledger, rc image |
| 4. Verify | `references/verification.md` | Baseline diff, red-proofs, artifact and runtime proofs |
| 5. Release | `references/release.md` | Pushed branch, tags and image, closed release ledger |

## Stage 1 quick path

```bash
git fetch upstream --tags            # full history, never --depth
git merge-base --is-ancestor <old-tag> <new-tag> || echo "divergent: port, not rebase"
git worktree add .claude/worktrees/<new-branch> -b <new-branch> refs/tags/<new-tag>
.claude/skills/porting-fork-patches/scripts/simulate-picks.sh <old-tag> refs/heads/<old-fork-branch> <new-tag>
```

The fork branch and its tag share a name, so pass full ref paths. The simulation script writes `sim.tsv` with one row per fork commit. Treat the conflict count as an upper bound because conflicts cascade, and as a floor for hazards because clean merges hide the worst defects.

Then measure drift per file the fork touches (`git diff --numstat <merge-base>..<new-tag> -- <path>`), list files changed on both sides, and check upstream log titles for the fork's areas to find absorbed patches. Absorption is a content question, not a SHA question.

Before the first pick, set up the runner and record the baselines. Write two untracked inputs in the port worktree:

- `docs/superpowers/port.env`, sourced by every script: `PORT_BASE` (cut point), `PORT_IMAGE` (upstream image at the cut point), `PORT_RUST_IMAGE`, `PORT_RUN`, `PORT_BASELINE`, `PORT_STATE` (run output, baselines, and backups outside the worktree), `PORT_SITE` (the image's Python package directory) and `PORT_PATH_MAP` (quoted, space-separated `old=new` prefixes for test paths upstream moved, may be empty).
- `docs/superpowers/suites.txt`, one suite per line: a name, then its pytest paths.

```bash
scripts=.claude/skills/porting-fork-patches/scripts
source docs/superpowers/port.env
bash "$scripts/baseline.sh" "$PORT_BASELINE/stock"
# once per source branch, from this worktree: TREE is a checkout of the branch,
# IMAGE and BASE are the upstream image and commit that branch was cut from
IMAGE=<image> TREE=<checkout> BASE=<commit> bash "$scripts/baseline.sh" "$PORT_BASELINE/<branch>"
```

## Rules that held in every port

1. **A clean merge is not a correct merge.** The worst defect of every port sat in a file that merged without conflict: duplicate method definitions that Python resolves silently, feature guards that invert, upstream capability gates with no hardware check. Run a redefinition lint on every merged file and read upstream's new code paths the fork never had to think about.
2. **Disposition every fork commit exactly once** (`DROP-*`, `KEEP-APPLY-CLEAN`, `KEEP-REAUTHOR`, `ADAPT`, `SPLIT`, `FOLD`, `NEW`) and give every `DROP` a check that fails loudly if the drop is wrong. Boot stock upstream with the fork's filters disabled before dropping anything whose failure is runtime-visible.
3. **Keep ported commits behaviorally equivalent to the source branch.** Adaptations are separate, labeled commits. Defects inherited from the source branch are fixed afterwards in their own commits, each with a red-to-green proof.
4. **Fold only adjacent commits**, or commits where no intervening commit touches the same files. Never split interleaved hunks with `git add -p`.
5. **Re-pinning a hash is not a fix.** Read the moved file and confirm its semantics before updating a pin.
6. **Record the baseline before the first pick**: use `scripts/baseline.sh`, with the exact invocation the final run will use, suites run serially, failures decomposed by class: red on stock, GPU-owed, regression. Gate each task on `scripts/new-red.sh` printing nothing, never on totals.
7. **Merge old test files into the new base, never check them out.** A checkout silently drops upstream's regression tests for that file.
8. **Verify the plan against the repository.** Every claim in a plan or fix wave carries a re-runnable check. Review at least two rounds, the second scoped to regions the fix wave changed, and stop when a round's confirmed defects are all regressions from the previous wave.
9. **A fresh reviewer per task who re-runs the gate.** The implementer's report is not evidence.
10. **Nothing outward-facing without the owner.** No push, no moving tag, no default-branch flip, no `latest`. Build under an rc tag. Generate the image diff from the pushed tip, scoped to image paths, and overlay it. Never copy the fork tree into the image. Install plugins with `pip install <dir>`.
11. **Keep the plan and ledger safe, and out of every commit.** Back the plan up outside the worktree and ban `git clean` in every dispatch. The ledger lives in the worktree and records every ruling, deferral and GPU-owed item with a name, a reason and an owner. The plan, the map, the ledger and the review findings stay untracked: `git ls-files docs/superpowers` prints nothing before every push. A ledger that was committed is removed by a history rewrite, not by a deletion commit.
12. **Treat commit messages, README prose, comments and test names as public.** No hostnames, addresses, names, topology or process narration, which includes task and decision labels, review rounds and what an earlier version of a patch did. Before the first push, read every message and the whole diff for it, fold follow-up commits into the commit they complete, and check that every commit the README names exists under that exact subject. A message-only rewrite must leave every tree hash unchanged.
13. **Record every deviation inside a vendored file.** An edit to a vendored copy (for example the pynvml P2P caps constants, which must be ints for the ctypes binding, where upstream ships trailing-comma tuples) dies silently at the next re-vendor, and the crash surfaces far from the cause. Each port's ledger lists every vendored-file deviation with its failing symptom, a collected test pins the deviation, and a dependency refresh re-applies and re-verifies the list.
14. **Finish with an adversarial whole-branch review, then re-review the fix wave for composition.** Task-scoped reviews cannot see cross-task seams, where one task's contract change meets another task's unchanged consumer, and a clean per-task record does not clear the branch. After the final task, run a whole-branch adversarial review; confirmed findings land as labeled fix commits, each red-observed first. The fix wave then gets its own scoped review for cross-fix interactions: per-fix tests never construct another fix's precondition, so individually correct fixes can compose into a defect. Whatever review machinery is available, the loop is whole-branch adversarial pass, labeled fixes, composition re-review over the fix diff.
15. **Validate performance against a live instance of the previous version, not recorded baselines.** Recorded numbers rot when the live configuration drifts, and a stale reference reads as a regression that does not exist. When both versions can run side by side, the comparison is the reference; the archived number is only a hypothesis. Boot the same image twice cold first: the difference between those boots is the noise floor, and a gate narrower than it, such as text equality of greedy output, is invalid on that stack. Compare graded answers and logprob drift there instead.
16. **Fixes in live-proven paths owe the corresponding live proof a re-run.** When a fix wave touches code a live proof already validated, re-run that proof against the new tip: unit suites cannot construct the cross-process and cross-rank interleavings the live path exercises, and the re-run is cheap next to a regression discovered in deployment.
17. **Serving validation runs an instance derived from the production deployment's resolved configuration.** Resolve the production stack to its effective values, then change only the image, the accelerator assignment, the network exposure and the storage mounts, so the real model, quantization and backend are exercised with nothing hand-transcribed. Give the instance its own container name, empty cache directories and a private shared-memory mount, so it shares no region, lock or cache with the live stack. Before choosing the network exposure, verify no retired deployment still holds a routing entry for it: a stale entry will scrape or route to whatever new thing answers there.
18. **Keep the README true after every window.** A row marked as waiting for a check is amended when the check runs, and a status names the specific check that has not run, as a fact about the artifact and never as a general label. Before a release, read each upstream pull request the README cites for its current state.
19. **Name the image by digest once a tag exists in two places.** A local tag can hold an older build than the published tag of the same name, and a pull policy that only pulls a missing image then boots the old code.

## Standing rulings across ports

- **Upstream first.** Where upstream provides a capability, use upstream's implementation, enabling it by configuration if needed. Keep only the tweaks upstream lacks, as separate labeled commits. Minimize custom code maintained.
- **Re-author by default.** Land the content and spirit of each fork change as fresh authored commits against the new base. The fork's history is the source of intent, not a patch series to replay. A fork commit whose diff applies with no context drift may land as `git cherry-pick -x`. A commit picked unchanged from upstream after the base keeps upstream's author and message and is dropped at the next base.
- **Mechanic.** Simulate cherry-picks only to map drift and find hazards. Landing is re-authoring against the upstream seam, with the fork commits named in the message. Name only commits reachable from a published fork branch.
- **The fork version is stamped in the image, not the tree.** The upstream build generates `_version.py` at image-build time, so the stamp is a layer that rewrites exactly the `__version__` string; the version tuple, commit id and distribution metadata stay on the base release. Mechanics and traps are in the release reference.

## Unsettled across ports

| Question | Working default |
| --- | --- |
| Is an upstream-side or static claim enough for `DROP-ABSORBED`? | No for anything runtime-visible, boot stock upstream. When no device is free at the drop point, the drop is carried on code-reading evidence and the boot probe is written down for the next GPU window. |
| Fix source-branch defects during the port? | No, land them after as labeled commits. Each entry gets a constructible red state, or is closed as no-defect with evidence, or stays GPU-owed with its bound recorded. |
| Baseline with known deterministic errors | Fix the invocation and re-record before the first pick. A device-dependent or network-dependent failure is not deterministic, so it is carried to its rerun window and ledgered rather than fixed. |
| Is a split admissible when its hunks are not adjacent to their new home? | No, leave it whole, unless the edits carry separate dispositions with their own checks: a kept edit pinned by a test, a dropped edit superseded by a named change. |
| Plugin packaging | `pip install <dir>` in every image. |

## Before starting a port

Use the previous port's plan (`docs/superpowers/plans/*-port.md`) as the structural template. Check the registry for the upstream image at the new tag, which has appeared more than a day after the tag. Never substitute a nightly image for a release tag's own image. A port onto a nightly commit uses the nightly image built from exactly that commit.
