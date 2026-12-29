# Verify the Port

Prove the mapped result is what you meant to ship: a real baseline, gates that can fail, an artifact that matches the tree, runtime behavior, quality, and documentation that claims nothing a gate did not support.

---

## 0. Preconditions

- The baseline exists before the first pick lands. A comparison taken after the change is not a
  comparison.
- The baseline was produced by the exact invocation the final validation will use. A baseline from
  a different command line, different flags, or different parallelism is not comparable.
- No two GPU suites run at the same time while a baseline or a gate runs. Parallel suites contend
  for devices and produce failures that read exactly like regressions.
- Nothing has been pushed, no image tag has moved, and the fork default branch is unchanged.
  Verification happens against local state.
- You have a known-good image of the branch you are replacing. Nearly every port question reduces
  to a comparison against it, so it must exist before the first question arrives.

---

## 1. Record the baseline honestly

- Write the baseline command into the plan verbatim, including flags, environment, and paths. The
  final validation runs that same string.
- A suite line may name a path the current tree does not have yet. `scripts/suite.sh` prints one
  `SKIP-MISSING <arg>` line into the run text and runs the other paths. Record the expected
  `SKIP-MISSING` lines, assert their absence on trees whose task created the path, and treat any
  other one as a finding. Bare pytest refuses the whole invocation on a missing path, and that
  empty result looks like a clean baseline.
- Fork-only test files do not exist on the base tree. Run them after the pick that lands them and
  treat their outcome as new coverage, not as baseline.
- Capture the full failure list yourself. The test cache mixes runs from different sessions, and
  stale entries from an older session make the cached list wrong.
- Decompose the baseline by class rather than by count. A baseline of 49 failures that are all
  device-capability or allocation failures is a different object from 49 failures spread across
  logic, and only the second one constrains you.
- Run the suites serially on a device. A server-boot suite running against a GPU suite has
  produced phantom failures that disappeared when both were re-run one at a time. CPU suites on
  separate trees may run in parallel chains under the comparison in `references/execution.md`.
- Give every failure class an owner: the GPU window, the environment with no window planned, or
  upstream. Only the first is discharged by a free card.
- Keep the baseline trees and the gate tree identical in the directories the runner mounts. A
  test that reads a fixture from an absent mount fails for a reason unrelated to the change.
- Take outcome counts from the junit and the collected count from the collect run. A module that
  errors or skips at collection is one testcase with no collected node id, so a row's outcomes
  can exceed its collected count.
- When the commits before the first pick touch only tooling and the ledger, record
  `git diff --quiet <base> HEAD -- vllm tests` exiting zero as the proof that the stock baseline
  is the cut point's code.
- Record the environment with the numbers: package versions, driver, hardware, model, and the
  flags under test. An unexplained difference later will be unresolvable.
- **Why:** a baseline you cannot re-derive is a feeling, not a reference. Its only value is being
  reproducible on demand.
- If the reference measurement turns out to be defective, say so and re-run it before comparing
  anything. A number collected on a broken build is worse than no number, because it looks like a
  threshold.
- Keep the baseline in the worktree ledger next to the plan, not in a scratch directory that gets
  cleaned.

---

## 2. Prove the gate can fail

- Every new test is observed red before its fix lands. A test written and passed in one sitting
  proves nothing about the bug it claims to cover.
- Re-derive the red signal. Revert the fix, run the test again, and confirm it fails on the
  expected assertion rather than on a collection error, a missing import, or a mock that no longer
  binds.
- Confirm the test value exercises the property. A test that passes with the property broken is not
  a gate, and it will silently retire at the next upstream refactor.
- Audit the committed evidence. Read the test file as committed at the fix and confirm it is the
  same body that failed, not a rewritten version that only ever passed.
- Gate on test names and counts as well as on the failure diff. A deleted, renamed, or skipped test
  produces no failure and is a silent regression. Collect the names before and after and diff them.
- Patch the symbol the module actually imports. A mock of a symbol the module no longer imports
  fails loudly instead of testing nothing, which is the good case, but it also means the mock has
  to be retargeted at the new call surface.
- Assert constants and types against the real module rather than against a local copy. A copied
  constant drifts from its source and the assertion keeps passing.
- Exercise the production entry points. A test that calls a private helper proves the helper
  works, not that the server uses it.
- Validate the gate harness against a live response before trusting its verdict. A harness that
  inspects the wrong field will report success on a broken response.
- **Why:** the whole cost model of a port assumes the gates are informative. One vacuous gate
  silently converts every later step into an assertion without evidence.
- For a change with several parts, revert each part alone and record which node ids fail. A part
  whose removal fails nothing needs a new test, or a fixture that stops masking it. When two
  mechanisms enforce one invariant, revert both before calling the tests vacuous, and name the
  redundancy.
- Beside reverting the fix, run a mutation that over-applies the new condition and one that moves
  its boundary. A surviving mutation is either equivalent by construction, recorded with the
  mechanism, or a coverage gap that gets a test.
- Make the mutation an edit that parses, and end every mutation proof with
  `git diff --quiet HEAD` exiting zero before the next commit.
- A test builder rewritten against a changed API is proven by replaying the source builder and
  comparing the generated inputs exactly.

---

## 3. Gate the code paths

- Fix open-failing harnesses first. A harness that is already red when you arrive will mask your
  own failures and you will not be able to tell them apart.
- Run every suite the port touched, not just the suites the new tests live in.
- Use persistent volumes for destructive tests such as wiping a cache tier mid-flight. A test that
  destroys shared state cannot be re-run without cleaning up after itself.
- Install package extras in a separate step from the tree install, and prove the tree survived:
  take a package location diff before and after the extras install, and fail the build loudly if
  the installed location moved.
- Keep the fail-loud drift contract at import. The check that the patched tree is still the patched
  tree must raise at import time rather than letting the engine serve quietly wrong code.
- Make load-time hooks idempotent. An install hook that runs twice, or that re-wraps after its own
  install, must not be able to double-apply or silently drop itself. Test the second run.
- Assert the upstream refusal you depend on. If the fork relies on upstream rejecting a
  configuration, assert that rejection so an upstream change that removes it fails your suite
  instead of changing behaviour underneath you.
- Densify the observation interval for rare races. A once-per-minute probe cannot see a
  once-per-ten-minutes failure, so shorten the interval and lengthen the soak when hunting one.
- Keep the collection of the failing path honest. If the test needed a stub for a tier it cannot
  build, use a stub that still exercises the wiring contract rather than skipping the case.
- When a CPU gate covers a directory that also holds server-boot tests needing a device, deselect
  those nodes explicitly, keep the unit nodes in the same files running, and list the excluded
  nodes as GPU-owed.
- A CPU test that compiles a kernel for the target architecture gates codegen and memory fit.
  Launch behaviour and numerics stay GPU-owed.

---

## 4. Prove the artifact is the artifact

- Regenerate everything from one build script. Two ways to build means the published image can
  come from the one you did not review.
- Verify the tag wiring without a multi-gigabyte build by running the script against a stubbed
  container client, and cover both the default-tag path and the explicit-tag path. The two paths
  have behaved differently before, with an explicit tag incorrectly stamping the moving tag.
- Inspect the registry manifest after pushing. Push output is not proof that the tag you wanted
  points where you think it points.
- Treat a cache hit as proof of byte identity only when the input was byte-identical. A cache hit
  on a changed input is a silent miss.
- Diff the package location inside the built image against the fork tree. This catches an install
  step that quietly swapped the tree for the published one.
- Verify the content of the running container, not just its tag. Confirm the fork code and the
  plugin are present and importable inside the container you are about to serve from.
- Check flag names against the pinned image's own help output. Flag spellings drift between
  releases, and a flag that is silently ignored looks exactly like a flag that worked.
- Verify the remote state with a remote listing before and after any outward-facing change, and
  confirm the default branch and the other published tags are untouched by name.
- Generate the artifact diff from the pushed remote tip, never from the local working tree, and
  confirm the local tree has nothing uncommitted that would be missing from the artifact.
- **Why:** every image is an overlay of a patch onto an upstream base. If the patch
  and the base are out of step, the running code is not the code you reviewed.
- Verify intermediate commits stay green as they land and that the final tree identity holds
  against the tree you validated. A green tip can hide a red commit that was later edited.
- Validate a tip by overlaying changed files onto an existing rc image only after comparing every
  other installed source file with the tip by hash, and confirming the native and Rust build
  inputs are unchanged since that image. Record the comparison.
- Compare the published image against the image the runtime runs used, on package versions and
  every package file, and run the serving smoke checks on the published image itself.
- Once a tag exists both locally and in the registry, name the image by digest. A pull policy
  that pulls only when the tag is missing runs the local build under the published name.

---

## 5. Prove the runtime

- Boot the new build against a known-good image of the old build and compare behaviour. One build
  at a time, or the comparison means nothing.
- Match the device passthrough to the docker release in play. Docker releases have rejected
  `--gpus "device=N,M"` outright with a Count-versus-DeviceIDs error; pass `--gpus all` and pin
  the devices with `CUDA_VISIBLE_DEVICES` instead.
- Verify the deployed configuration matches the fix. Model path, flag set, tier sizes, and cache
  directories are all part of what you are testing. A wrong model path produces a stack that boots
  cleanly and serves the wrong thing.
- Read the resolved values out of the boot log rather than out of the config file. The log states
  what was actually applied, including the mode the engine decided to run in and the dtype it
  actually selected.
- Take the cache capacity from the resolved boot-log numbers. The configured value and the
  effective value differ often enough that tuning from the config alone misleads.
- Gate the tier spill and restore path explicitly. Fill the tier until it spills, then prove the
  restore path returns what was stored.
- Run a cold restart gate. Restart the engine, restore from the disk tier, and compare the served
  output byte for byte against the pre-restart output.
- Soak at full context with a marker in the output so you can tell the soak traffic from the
  ordinary traffic when you read the logs.
- Serialize load runs. Concurrent load runs against the same engine produce a measurement of
  contention rather than of the change.
- **Why:** the failure classes that survive unit tests are the ones that only appear across a
  restart, a spill, or a saturated device. The runtime is where they live.
- Re-run the serving validation after every fix that touched a runtime path. A serving result
  collected before the fix describes the old code.
- Give each validation boot its own container name, empty cache directories and a private
  shared-memory mount, so it shares no region, lock or cache with the live stack.
- Compare two image versions under the largest configuration both can run, name the combinations
  that could not be compared, and record error and warning line parity across the boots.
- Before attributing hits or restores to a tier, read the counters of every cache in the stack
  and name the one that separates the tier under test. When none does, record the limit.
- When switching a cache format or dtype, audit the environment variables that pin
  format-specific values. A stale one makes the new format fail at load and reads as an image
  difference.
- Run a node that fails on a card against the stock image on the same card and record both
  outcomes. Only a failure stock does not share belongs to the port.
- A serving profile does not reach the offload tiers by itself. Send more unique prompt tokens
  than the device cache holds between a prompt and its repeat, then read the tier's own hit
  counter and compare the greedy output with the cold one.

---

## 6. Prove quality did not move

- Determinism is not correctness. Byte-identical output across two runs of the same build says
  nothing about whether the output is right.
- Scope the determinism claim precisely: same prompt, same build, same configuration. Do not
  present it as a property of the model or of the port.
- Check output quality separately from output stability, with an actual quality measurement.
- Qualify the quality number against the stored baseline and against the noise floor of the
  harness. A change smaller than the noise is not a change.
- Measure the benefit at an identical memory pin. A win that also changes how much memory the
  engine uses is not a like-for-like win.
- Re-run the benchmark when the baseline was defective. Comparing a fresh run to a compromised
  baseline produces a false regression, and the false regression then drives a wrong decision.
- Recalibrate whenever the model or the quant changes. A calibration sidecar measured on one
  checkpoint does not transfer to another, so collect your own on your own shape rather than
  serving someone else's artifact.
- Corroborate a recalibration against an independent reference run before adopting it. Two
  measurements that agree are worth one that agrees with itself.
- Regenerate the calibration artifact from the raw measurements. Editing the output file breaks
  the chain back to the data that justifies it.
- Merge calibration dumps by taking the union maximum per key, so a merge never lowers a ceiling
  that a stricter run established.
- Read the clip counters as a distribution, not as a single line. One element past the ceiling is
  a tail poke, while counts that climb every interval mean the ceiling is in the wrong place and the
  scale needs recalibrating.
- **Why:** a port can preserve every functional gate and still ship a model that answers worse.
  Quality gates catch only the regressions that the functional gates cannot see.
- Measure the noise floor by booting the same image twice cold on the stack under test. When the
  difference between those boots exceeds a stored band, the band is invalid on that stack.
- Do not compare greedy text across images. Compare a graded battery of answers, and report the
  mean logprob difference between images against the same-image difference.
- When a known ordering nondeterminism prevents an exact comparison, compare on a build that
  removes only that source, record that the build is not part of the branch, and qualify the
  result as exact modulo the named source.
- Benchmark every shape the change touches, including the ones where the win is absent, and
  record a ruling that names the worst shape's cost when one regresses.
- Record the cache state each measurement ran under. Repeat a run that read mostly from a disk
  or external tier with the cache cleared before comparing configurations.

---

## 7. Triage failures before diagnosing them

- Reproduce the failure before you trust any diagnosis, including your own.
- Treat a user correction as a hard rule over your analysis. When the maintainer says a path works
  fine and the comment claiming otherwise is wrong, the comment is what gets removed.
- Change one variable at a time. Two changes at once give you a result you cannot attribute.
- Isolate variables by bisection rather than by intuition when a failure appears only under load.
- Group warnings by request and by time before reading them. A burst of identical warnings across
  many requests is a different thing from the same warning repeated by one request.
- Classify transient saturation separately from corruption. A store that fails while the tier is
  pinned at its ceiling is a capacity symptom, and it resolves when the ceiling moves.
- Do not trust the severity label on a log line. A line logged at error level inside a
  best-effort background thread may be a benign failure, and a line logged at info level may be the
  only evidence of a real problem.
- Correlate the symptom with the deployment date and the logs from the window in which it first
  appeared. Symptoms that predate the port are not caused by the port.
- Match structures one for one when you claim two implementations are equivalent. Count the
  pieces on both sides.
- Instrument the running system when static reading cannot settle a behavioural question. A
  temporary counter answers what code inspection guesses at.
- Escalate content-correctness questions to whoever owns the response contract. Whether an answer
  is acceptable is not a question the port should answer on its own.
- Re-test a blocker under clean conditions before you treat it as a blocker. Device contention,
  leftover state, and orphaned processes all masquerade as real failures.
- Recalibrate an invariant when reality contradicts it. An invariant that fires on valid states
  is a hypothesis that failed, and the right response is to narrow it to the states that are truly
  impossible, then make sure it still fires for those.
- **Why:** most of the wasted port time goes into diagnosing failures the port did not cause, and
  the failure of a diagnosis is cheap to fix only if you catch it early.
- When one node fails many later nodes in the same file, run the file alone and then with the
  suspect node first. A test that mutates a shared module-level object poisons the rest of the
  process.
- A node the comparison reports lost may only carry a new id. A case the fork inserts into a
  parametrize list shifts the index in every id after it. Compare the parameter values on both
  sides before recording a loss.
- A base whose compiled extension links the driver library cannot import its platform module in
  a container without devices, on stock and on the port alike. Record the nodes that need that
  import as device-owed and run them on a card.

---

## 8. Verify the documentation against the truth

- Check every documentation claim against ground truth in the repository, not against your notes
  from the port. Each claim needs a check you can re-run.
- Mark gates that have not run as pending. A document that describes an unproven state as
  achieved is worse than an absent document, because it will be trusted.
- Run the claim check adversarially and accept that it will find wording that overstates the
  evidence. Those catches are the point of the pass.
- Keep hostnames, addresses, personal details, fleet topology, and internal process language out
  of public documentation and out of commit messages.
- State verification limits in public documentation as facts about the artifact: which hardware
  a change ran on and which it did not. The work list, its owners and its windows stay in the
  private ledger.
- Check every commit subject quoted in a README table against the branch log by string equality,
  and each row's description against what the commit carries. Repeat the check after any history
  rewrite.
- Read the live state of every upstream PR and issue the documentation cites. A PR recorded as
  open at one port is often closed or merged by the next.
- Re-read the documentation after every window and every roll. A status written as pending goes
  stale the moment its check runs.
- Keep commit messages declarative and short, describing what the diff does rather than how it
  was reached.
- The README describes this branch only. It carries no list of earlier branches and no status
  that says whether a patch came from one: every port re-evaluates each patch, so a row states
  what the commit does, where it stands upstream and any check that has not run.

---

## 9. Mechanically compare the port against its source

After the review waves close, diff every re-authored port commit group against the fork commits
it ports. Reviews judge behavior and design; this pass is mechanical equivalence, and it catches
what judgment normalizes away.

- Group the fork commits by change and pair each group with the port commits that landed it.
  Diff the landed file states against the fork's, line by line and by blob hash, so a moved
  block reads as a move and a rewritten one does not.
- Every delta is an explained adaptation, a ledgered defect, or a finding. An adaptation's seam
  claim is checked against the new tag, not against memory: the upstream side of every
  adaptation is a commit that can be read.
- Record drift counts as a defect even when the code is right. A commit message or ledger line
  that claims a mechanism the source never had is a false record, and this pass is where those
  surface.
- Close with one row per group: disposition, check, result. The pass ends when every row is
  clean or ledgered.
- A task that lands a source branch's commits cleanly records
  `git diff --stat <source-branch> HEAD -- vllm tests` printing nothing as its own equivalence
  gate. The whole-branch comparison still runs against every source at the final tip.
- When the source is the previous port of the same stack, rolled onto a newer base,
  `git range-diff <old-base>..<old-branch> <new-base>..<new-branch>` pairs the commits. An entry
  that differs by its pick trailer alone applied unchanged. Every other entry is a hand
  resolution, read against the upstream change that forced it, and those entries are the review
  surface of the roll. A commit on one side only is a drop or a port-only commit and carries its
  own disposition.

---

## 10. The final gate list

Before the branch is pushed and the image is promoted, every one of these must be true and
recorded:

- The baseline exists, uses the final invocation, was captured serially, and its failure classes
  are decomposed.
- Every new test was observed red before its fix, and the red signal was re-derived from the
  reverted code.
- No test the baseline passed is missing: `scripts/new-red.sh --whole-reference <run-dir> <ref-dir>`
  prints nothing beyond ledgered nodes, against stock and against each source branch's reference.
  Every printed line is accounted for, and a node that fails or skips on stock at the cut point
  is not lost by the port.
- Every commit landed after the final sweep is recorded with the gate that covered it and the
  suites that were not re-run.
- `git ls-files docs/superpowers` prints nothing, and no commit in the range adds the plan or
  the ledger.
- Every re-authored commit group has been mechanically diffed against its source fork commits,
  and every delta is an explained adaptation or a ledgered finding.
- Every suite the port touched has been run, and the failure set is the baseline set plus nothing
  new after environmental failures are separated out.
- The artifact diff comes from the pushed tip, the working tree is clean, and the package location
  inside the built image still points at the fork tree.
- The registry manifest shows the intended tags, and the default branch and the other tags are
  unchanged.
- The new build has booted against a known-good image, produced coherent output, restored from the
  disk tier byte for byte after a cold restart, and soaked at full context.
- The quality measurement sits inside the noise band of the stored baseline, or the deviation is
  explained and accepted.
- The documentation makes no claim that a gate did not support.
- Nothing in the branch, the tags, or the messages leaks hostnames, addresses, personal details, or
  internal process language.

---

## Worked examples, one line each

- **A red gate that was not a gate:** a test mocked a symbol the module had stopped importing, so
  it failed loudly on every run and nobody could tell whether the property was covered. Retargeting
  the mock at the real call surface produced the first honest result.
- **A baseline that lied:** two GPU suites were baselined in parallel and the contention failures
  landed in the baseline. Re-running them serially moved 17 errors down to a stable 7 plus 10, and
  the real red signal only appeared after that.
- **A fix that silenced rather than corrected:** a capacity invariant computed coverage from full
  chunks only and ignored the tokens carried by the boundary key, so every partial-tail restore
  looked like a violation. Narrowing the invariant to truly impossible states kept the signal
  meaningful.
- **A cross-version diff that proved nothing:** the older engine produced different output for the
  same prompt across runs, so the output comparison between versions had no signal. The comparison
  moved to quality evaluation, and the stability check stayed inside one build.
- **An artifact that was not the tree:** a build step installed the published package and pulled
  the fork's tree out of the image. The location diff before and after the install turned a silent
  substitution into a build failure.
