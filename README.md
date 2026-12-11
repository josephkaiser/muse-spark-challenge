# Muse Spark Open Kernel Challenge

My final entries to the [Open Kernel Challenge](https://openkernelchallenge.dev) (Meta × Paradigm × Andromeda, November 2026): faster GPU kernels and an SGLang serving patch for Meta's Muse Spark Open on NVIDIA H200, each timed against stock SGLang.

## Results

Kernel track: **#45 overall**.

| Kernel | Speedup over SGLang | Rank |
|---|---:|---:|
| [Routed experts (MoE W4A16)](kernels/muse_moe_w4a16/submission.py) | 2.641× | #18 |
| [Prefill layer](kernels/muse_prefill_layer/submission.py) | 1.990× | #21 |
| [Attention decode](kernels/muse_attention_decode/submission.py) | 2.804× | #51 |
| [Decode layer](kernels/muse_decode_layer/submission.py) | 2.369× | #54 |
| [BF16 projections](kernels/muse_bf16_proj/submission.py) | 1.565× | #230 |

Serving track: **2.446×** stock SGLang's throughput at stock interactivity, on a full 8×H200 node serving multi-turn coding conversations at 1, 4, 16 and 32 users.

## Layout

- `kernels/<problem>/submission.py`: the scored file for each problem, byte for byte. To run one, set up the problem with the challenge's `okc` tool (`okc init <problem>`), drop this file in and run `okc check`.
- `serving/patch.diff`: the scored patch to SGLang at `297e54fd`; `serving/flags` holds its launch flags. Apply with `git -C sglang apply ../serving/patch.diff`.
- `tools/okrun`: runs `okc` on an exact snapshot of a kernel from a remote dev box and keeps each run's results.

## License

Apache-2.0. The kernels build on Adrian's open muse-spark-open-kernels and others' work, credited in each file's header.
