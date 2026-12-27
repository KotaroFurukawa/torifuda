# Third-party notices for Torifuda 0.5.0

KotaroFurukawa licenses Torifuda's original code, documentation and examples
under the [MIT License](LICENSE). The distribution also contains the Qwen4
tokenization pattern described below, covered by Apache-2.0. The package
metadata lists both licenses because they cover different parts.

Torifuda grew out of a local Clef-2 implementation developed alongside Strata.
Version 0.3.0 introduced ordered batches of up to eight inputs in the CLI and
Python. Each input has its own computation. With Q4 expert weights, inputs
can share transfers within a layer. The local SystemOne endpoint accepts
one input per request. Each input can contain multiple questions.
BF16 remains the default. Neither the original model nor a converted pack
is included.
Torifuda builds against a separate, unmodified Strata checkout.

## Strata

Torifuda uses [Strata](https://github.com/Niko1221/Strata) as a build dependency
for its Qwen4 kernels. The Git entry at `third_party/strata` pins the source
revision. The source tar records that commit in `STRATA_REVISION` and
excludes the separate checkout. The BF16 mixer in `native/bridge.cu` adapts
`hc_mix_kernel` from Strata’s `engine/src/q4lite/q4_glue.cu`. The following notice comes from Strata's [LICENSE](https://github.com/Niko1221/Strata/blob/7db50583baa0cb355bcb156cd51651260c771546/LICENSE).

```text
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## ggml

The pinned Strata engine provides ggml headers. This notice is from the
[vendored license](https://github.com/Niko1221/Strata/blob/7db50583baa0cb355bcb156cd51651260c771546/engine/third_party/ggml/LICENSE).

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Cloudflare Clef-2 and Qwen4

The [model card](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/README.md)
and [license](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/LICENSE)
identify Apache-2.0 for the pinned release. The upstream license carries
the notice **Copyright 2026 Alibaba Cloud**. Its [full text is included
here](LICENSES/clef-2-LICENSE.txt).

[Torifuda's tokenizer](src/torifuda/inputs.py) uses the regular expression
`Qwen4Tokenizer.pat_str` from
[`tokenization_qwen4.py`](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/tokenization_qwen4.py#L33).
KotaroFurukawa regrouped the string literals and integrated the unchanged
pattern directly into `tiktoken.Encoding` in 2026. Torifuda reads the ranks
and special tokens locally and implements its own request handling.

Obtain the weights, vocabulary, configuration and model Python files
separately. After user consent, the runtime executes the verified
`joint_schema_model.py`. The source release includes file digests and
excludes the model files and compiled libraries.

Python packages and the external CUDA toolchain retain their respective licenses.
