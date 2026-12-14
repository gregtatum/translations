# Implementation methodology and benchmarks

This document covers how `fxtranslate` was built and how it performs. It's background for the curious, not required reading to use the engine — for that, see [`crates/fxtranslate/README.md`](./crates/fxtranslate/README.md).

## Implementation methodology

This project was built using AI assisted code generation. A cheat-proof harness was built to use the backing Marian inference as an oracle. An agentic loop was created to go through each opcode in the graph to match the underlying reference implementation using numeric similarity, rather than byte similarity. The agent was given access to the underlying Marian implementation. This implementation was the vendored fork of [browsermt/marian-dev](https://github.com/browsermt/marian-dev) that has been maintained by [mozilla/translations](https://github.com/mozilla/translations) for the Firefox translations program. A domain-expert in translations ([gregtatum](https://github.com/gregtatum/)) directed the code generation using the harness, and validated the implementation results for correctness.

The project was implemented in the following phases:

 * Get the `mozilla/translations` project building on macOS ARM outside of Docker.
 * Build the oracle harness so that the model's internal memory can be introspected.
 * Run the agent in a loop to implement the opcodes.
 * Continue with cheat-proof tests for implementing the full copy of the Marian expression graph, including building the SSRU network.
 * Bypass tokenization, and verify translations produce sensical and compatible translations.
 * Integrate gemmology into the operations and verify correctness.
 * Do memory and performance optimizations to get performance equivalent with the reference implementation.
 * To do this a cheat-proof perf harness was built with [dhat-rs](https://github.com/nnethercote/dhat-rs), RSS measurements, [samply](https://lib.rs/crates/samply), and https://www.npmjs.com/package/@firefox-devtools/profiler-cli. The harness was able to do it's own perf analysis through natural language.
 * Status quo performance improvements were applied, e.g. key-value caching and batching. This heavily used the reference implementation to find gaps in the initial implementation.
 * Novel memory improvements were applied by leveraging Rust's zero-cost memory abstractions, and choosing the appropriate allocators to improve actual RSS memory usage. Vanity-only memory metrics like eliminating small allocation churn were discarded as not actually improving the cheat proof metrics.
 * Cross-platform gemmology support was added and verified where possible using CI resources. These are documented in [gemm-backends.md](./gemm-backends.md).
 * A batteries included translator-cli crate was built to provide ergonomic access to translations.

## Performance and memory

Care was taken to make this implementation as light and performant as possible, as the goal is for these models to be embeddable in on-device environments where memory and CPU performance are at a premium.

The benchmarks below compare identical work: the **same 28.4 MiB en→ru `base` model** (dim-emb 512, FFN 2048, 6 encoder / 2 SSRU decoder layers, tied 32k embeddings), the **same corpus** (Firefox's own *Frankenstein* benchmark page: 103 paragraph blocks, 9,513 words), single thread, shortlist off, on Apple Silicon. Although the model occupies only 28 MiB on disk, its in-memory footprint is substantially larger due to the large token embedding ("Wemb") table, intermediate activation buffers, and the transformer's per-layer key/value tensors retained during attention. As a result, a model of this size naturally expands to many times larger than its on-disk size while translating.

| engine                                 | words/s | translate | settled RSS | peak RSS |
| -------------------------------------- | ------: | --------: | ----------: | -------: |
| fxtranslate (Rust)                     |    1267 |     7.5 s |     149 MiB |  164 MiB |
| marian `block-bench` (native C++)      |    1323 |     7.2 s |     298 MiB |  298 MiB |
| Firefox (Wasm, Full-Page Translations) |     419 |    22.9 s |     355 MiB |        – |

Note that the Firefox inference process running Wasm includes other features such as a full SpiderMonkey engine and is only one process among many, so it is not an apples-to-apples comparison, and expected to be larger and slower.

- **Throughput: 0.96× native marian, ~3.0× the shipping Firefox Wasm path.** After the gemmology kernel swap both fxtranslate and marian spend ~80% of their time in the *same* i8mm GEMM kernel, so the remaining ~4% is how much GEMM work each issues, not kernel speed.
- **Memory: the lightest of the three** — 149 MiB settled is half of native marian's and 58% under Firefox's inference process alone. This is the payoff of running the embedding table and output projection in int8 (no retained f32 copy) and adopting a page-returning allocator (jemalloc); memory-mapping the model (`Engine::load_mmapped`) trims settled RSS further still.

The figures above are single-threaded. Two optional, off-by-default features add CPU parallelism (the default build stays single-threaded and deterministic, matching the wasm path):

- **`threads`** — data-parallel batch translation. `Engine::translate_batch` / `greedy_batch` spread a batch's independent sentences across worker threads that share **one** read-only copy of the weights (each worker keeps its own thread-local scratch), so throughput scales with cores while memory grows only by a few MiB of activation state per worker — not a whole model per thread. Call `Engine::with_threads(n)`. Measured ~6.6× throughput on an 18-core machine, output bit-identical to single-thread.
- **`gemm-threads`** — splits one large int8 matrix multiply (the full-vocab output projection and the encoder layers) across cores via a persistent pool in the gemmology shim (size via `FXT_GEMM_THREADS`). This speeds up *single-sentence* latency (~1.68× decode), which the data-parallel path can't, at essentially no extra memory.

Both are bit-identical to the single-thread engine — they split independent sentences or disjoint output columns — so the fidelity guarantees are unchanged. See [notes/11-threading-opportunities.md](./notes/11-threading-opportunities.md) for the analysis and full scaling/memory tables.
