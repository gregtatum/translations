# fxtranslate model architecture

[What this doc covers, and the one-sentence pitch: Transformer encoder + SSRU decoder, not a standard Transformer decoder]

## Top-level dataflow

Translating a sentence happens in two phases. First, the encoder reads the entire source sentence and builds a representation of it, often called the context. The encoder is a transformer, a widely used architecture that lets every word in the sentence directly consider every other word in the sentence while building that representation. This happens exactly once per translation, no matter how long the output ends up being.

Second, the decoder generates the translated sentence one token at a time, where a token can be a whole word or a smaller piece of a word. Each time it produces a new token, it feeds that token back in as the starting point for producing the next one. This continues until the decoder produces a special marker that signals the end of the sentence, or until it reaches a length limit.

Because the encoder's output already describes the whole source sentence, the decoder does not need to re-process the source for every token it generates. The context from the encoder is computed once and reused at every step of decoding. This is why translation speed depends mostly on how long the output sentence is, not on how long the input sentence is.

A standard transformer decoder would look back over every token it has already generated each time it produces a new one, which gets slower and takes more memory the longer the output grows. This model avoids that by using a different mechanism called an SSRU in place of that lookback step. Instead of re-examining its full output history, the SSRU carries forward a compact summary that gets updated with each new token. This summary lets the decoder remember what it has already produced without recomputing everything from scratch at every step.

### Sentence segmentation (preprocessing)

Every model produced by the Firefox Translations training program is trained to translate one sentence at a time, and each one has a limit on how many tokens it can handle at once, called a context window. If the input is longer than that window, the model does not simply get confused. It quietly stops early and the rest of the text is lost.

To avoid that, any input longer than a single sentence gets split into individual sentences before translation. Each sentence is translated on its own, well within the model's limit, and the results are stitched back together afterward. The original spacing between sentences is preserved, so the rejoined text reads as a single document even though each piece was translated separately.

Splitting text into sentences sounds straightforward, but doing it well is harder than it looks. A period does not always mark the end of a sentence, for example in an abbreviation or an initial. This project uses ICU4X, the same Unicode text segmentation library that backs Firefox's own sentence splitting, so text gets split into sentences the same way whether it goes through this engine or through Firefox directly. ICU4X is wired in behind a cargo feature called icu-segmenter. The bare library leaves it off to stay small, but the published command line tool and language bindings all turn it on, so most people get it automatically. With the feature off, a simpler fallback splits sentences using basic punctuation rules instead.

## Encoder layer (standard Transformer)

The encoder is a standard Transformer encoder, the same architecture introduced in the original "[Attention Is All You Need](https://arxiv.org/abs/1706.03762)" paper. Each layer combines self-attention, which lets every word in the sentence look at every other word, with a small feed-forward network applied to each position on its own.

[Firefox Translations](https://github.com/mozilla/translations) trains many different models across language pairs and size tiers, so there is no single model this project targets. Each model's own configuration specifies how many of these layers to stack, and six is the value typically used across the models, though that count is not fixed by the architecture and could differ.

For a deeper explanation of how a Transformer encoder works, the [original paper is worth reading directly](https://arxiv.org/abs/1706.03762), as is Jay Alammar's widely used visual guide, "[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)." Note that the decoder here follows a different architecture.

## The SSRU decoder layer

A standard Transformer decoder layer has three parts: masked self-attention over the tokens generated so far, cross-attention that looks at the encoder's output, and a feed-forward network. This model keeps the cross-attention and the feed-forward network, but replaces the self-attention part entirely. There are no self-attention weights in the decoder at all.

Self-attention gets more expensive as the sequence it looks back over grows, since every token has to compare itself against every other token. This is O(n²) complexity (the work grows roughly with the square of the sequence length, not just the length itself). The encoder only pays that cost once, because it reads the whole source sentence in a single pass. A standard Transformer decoder would pay it over and over, since it runs once per output token, and each of those steps would need to look back over everything generated so far. Avoiding that growing cost on the decoder side, where it would otherwise be paid on every single step, is a large part of why this model is fast enough to run on a CPU.

In place of self-attention is the SSRU, short for Simpler Simple Recurrent Unit, introduced by Kim and colleagues in the WNGT 2019 paper ["From Research to Production and Back: Ludicrously Fast Neural Machine Translation."](https://aclanthology.org/D19-5632/) Instead of attention, the SSRU keeps a single running summary for each decoder layer, a compact vector carried forward from one token to the next. At every step, a small learned gate decides how much of that summary to keep and how much to overwrite with new information from the current token, similar to how a running average slowly updates as new numbers come in. That gate is the only mechanism standing in for everything attention's lookback would otherwise do, and because each step only ever reads the single summary from the step before it, the work per step stays constant no matter how long the output gets.

## Embeddings and positional encoding

Before any of this happens, each token has to become a vector the model can work with. This model uses a single embedding table to look up that vector, and reuses the same table three ways: to embed the source sentence, to embed the target sentence as it's generated, and to turn the decoder's final output back into word probabilities at the end. Sharing one table across all three roles keeps the model considerably smaller, since a large vocabulary would otherwise need several copies of what is already one of the biggest pieces of the model.

There is one exception. For language pairs that mix very different scripts, such as Chinese, Japanese, or Korean paired with English, the source and target sides use separate vocabularies and separate embedding tables instead of sharing one.

Because this embedding step doesn't know where in the sentence a token sits, the model also adds a positional encoding to each token's vector, so the model can tell word order apart. This uses the same sinusoidal positional encoding described in the original Transformer paper linked above.

## Output projection and decoding

This engine always decodes greedily: at each step it scores every word in the vocabulary and picks the single best one, then moves on, scoring the full vocabulary this way by default. A faster alternative, called a lexical shortlist, narrows down how much of the vocabulary gets scored by only considering a short list of candidate words for each source word. That candidate list comes from a table built ahead of time from word alignment statistics gathered over the training data, mapping each source word to the target words it has most often aligned to. It is off by default, only attached when a caller opts in through `Engine::with_shortlist`.

Shortlisting is a known footgun. Restricting the model to a candidate list can leave out the correct word entirely, and shortlisting sentence by sentence causes a real drop in translation quality, with mistranslations and occasional invented words, worse for morphologically rich languages like Russian that build words out of many small pieces. Building the candidate list across a whole document instead of one sentence at a time recovers most of the lost quality, but that version has not been built.

This is a deliberate trade against how larger systems behave. The teacher models this project's models are distilled from decode with beam search instead, keeping several candidate translations in progress at once before committing to the best one at the end. Beam search tends to produce slightly better translations, at several times the computational cost. Training a smaller model to imitate a teacher's beam-searched output lets that smaller model reach similar quality with plain greedy decoding, which is why this engine never needs the more expensive option.

## Precision: int8 and float32

### All GEMMs are shifted int8 affines

The vast majority of a translation model's work is matrix multiplication. By default, this project runs that math in int8 instead of the 32-bit floating point numbers machine learning normally uses, which makes the model both smaller on disk and noticeably faster to run, since smaller numbers move through memory faster and modern CPUs multiply them more quickly. This tradeoff is a major reason this engine is fast enough to run on-device instead of needing a server GPU.

The exact int8 math differs by CPU, since different chips offer different instructions for doing it quickly. This project ships several interchangeable backends and picks whichever one the current machine supports, falling back to a plain, portable version when none apply. See [gemm-backends.md](./gemm-backends.md) for what those backends are and how one gets chosen.

### The two containers

Every model ships two ways: a quantized int8 file, used in production, and a plain float32 file with the exact same trained weights, used only to check the quantized version's quality against an unquantized reference. This engine can load either one and detects automatically which kind it was given.

### The shipped config lies

Every model file embeds a configuration block written by the original training framework, and it should not be trusted at face value. That framework supports many different architectures, so the embedded config still describes options this particular exported model does not use. It claims, for instance, that the architecture is a standard Transformer, when only the encoder actually is one, since the decoder's self-attention has been replaced entirely, as covered above.

Because of this, the engine never reads the config to figure out the model's architecture. It assumes the one fixed shape these models actually use, and only pulls a handful of specific numbers out of the config, such as how many layers to stack, falling back to the shapes of the tensors actually present in the file whenever a number looks unreliable.
