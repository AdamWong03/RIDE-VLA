# Local changes to `third_party/starVLA`, as a patch

`third_party/starVLA` is a submodule pinned at `985c223` (upstream `starVLA/starVLA`, not a
fork this project owns), but it carries local working-tree edits that the reported numbers
depend on. They are recorded here instead of being committed into the submodule, so the parent
repository is reproducible without rewriting someone else's git remote.

`starVLA-pi05-eval.patch`, `starVLA-pi05-speedups.patch` and
`third_party/patches/libero-plus-eval-client.patch` are **historical**: each is a strict subset
of `starVLA-local-changes.patch`, kept so old experiment notes keep their references, and they
no longer apply once the shared files gained later changes. Apply the snapshot instead — the
eval scripts do exactly that, idempotently.

> **If `git submodule update --init` cannot find `third_party/starVLA`'s recorded commit**, that
> is expected: the parent records a commit that exists only in the authoring clone (this remote
> is upstream `starVLA/starVLA`, which cannot be pushed to). Fall back to the patch — it is
> byte-identical to that commit's diff, verified with
> `diff <(git -C third_party/starVLA diff 985c223 4e28c85) patches/starVLA-local-changes.patch`:

```bash
# reproduce the working tree the reported runs were made with
git -C third_party/starVLA checkout 985c223
git -C third_party/starVLA apply ../../patches/starVLA-local-changes.patch

# what is in it
git -C third_party/starVLA apply --stat ../../patches/starVLA-local-changes.patch
```

Eight files, 501 insertions:

| file | what it changes |
|---|---|
`starVLA/model/framework/VLM4A/PI0.py` | the π0.5 forward the runs used (action head wiring, state input, dtype) |
`starVLA/dataloader/gr00t_lerobot/{datasets,video}.py`, `lerobot_datasets.py` | frame decoding for the LeRobot video backend (the AV1 path) |
`deployment/model_server/{policy_wrapper,policy_norm_processor}.py` | normalization at serving time, which the eval protocol depends on |
`examples/simBenchmarks/{LIBERO,LIBERO-plus}/eval_files/eval_libero.py` | the evaluation client (per-shard task ranges, action un-normalization) |

This is a snapshot, not a maintained patch series: if the submodule is updated, re-generate it
with `git -C third_party/starVLA diff > patches/starVLA-local-changes.patch` and re-check the
table above.
