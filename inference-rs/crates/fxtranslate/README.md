# fxtranslate - An embeddable CPU-optimized translation engine running Firefox models

[Firefox uses high quality](https://support.mozilla.org/en-US/kb/website-translation), lightweight, CPU-only [translation models](https://mozilla.github.io/translations/firefox-models/) with a focus for on-device translations. This project is a Rust rewrite of the translations engine using the same [gemmology](https://github.com/mozilla/gemmology) matrix math library as Firefox. The `fxtranslate` crate is the underlying library, but there is also the [fxtranslate-cli](https://crates.io/crates/fxtranslate-cli) tool, which is a batteries-included command line tool that lets you download the Firefox models, and run them through either an interactive terminal, or through piping through stdout.

## Usage

Most likely you will want to use one of the packaged CLI versions of `fxtranslate`, as this crate is only the embedding library.

 * Rust – https://crates.io/crates/fxtranslate-cli
 * JavaScript - https://www.npmjs.com/package/fxtranslate (Wasm port)
 * Python - https://pypi.org/project/fxtranslate (Native bindings)

##
