# Third-Party Licenses

YAIME source code is open-source software licensed under the Apache License, Version 2.0 (see `LICENSE` and `NOTICE`).
The core engine source code and bundled base dictionaries link or transform the following permissive third-party works with no copyleft (`GPL`, `LGPL`, `AGPL`) or ShareAlike (`CC-BY-SA`) components. Optional Wikipedia-augmented neural model weights are distributed separately under `CC-BY-SA 4.0` (see Section 6).

---

## 1. Google Mozc Open-Source Dictionary (`dictionary_oss`)

- Upstream: `https://github.com/google/mozc` (`src/data/dictionary_oss/`)
- License: BSD 3-Clause License (Google) + IPAdic (NAIST-2003 / ICOT Free Software) + Okinawa Dictionary (Public Domain)

### Mozc (`BSD-3-Clause`)

```text
Copyright 2010-2018, Google Inc.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.
  * Redistributions in binary form must reproduce the above
    copyright notice, this list of conditions and the following disclaimer
    in the documentation and/or other materials provided with the
    distribution.
  * Neither the name of Google Inc. nor the names of its
    contributors may be used to endorse or promote products derived from
    this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### IPAdic (`mecab-ipadic-2.7.0-20070801`, included in Mozc `dictionary_oss`)

```text
Copyright 2000, 2001, 2002, 2003 Nara Institute of Science
and Technology.  All Rights Reserved.

Use, reproduction, and distribution of this software is permitted.
Any copy of this software, whether in its original form or modified,
must include both the above copyright notice and the following
paragraphs.

Nara Institute of Science and Technology (NAIST),
the copyright holders, disclaims all warranties with regard to this
software, including all implied warranties of merchantability and
fitness, in no event shall NAIST be liable for
any special, indirect or consequential damages or any damages
whatsoever resulting from loss of use, data or profits, whether in an
action of contract, negligence or other tortuous action, arising out
of or in connection with the use or performance of this software.

A large portion of the dictionary entries
originate from ICOT Free Software.  The following conditions for ICOT
Free Software applies to the current dictionary as well.

Each User may also freely distribute the Program, whether in its
original form or modified, to any third party or parties, PROVIDED
that the provisions of Section 3 ("NO WARRANTY") will ALWAYS appear
on, or be attached to, the Program, which is distributed substantially
in the same form as set out herein and that such intended
distribution, if actually made, will neither violate or otherwise
contravene any of the laws and regulations of the countries having
jurisdiction over the User or the intended distribution itself.

NO WARRANTY

The program was produced on an experimental basis in the course of the
research and development conducted during the project and is provided
to users as so produced on an experimental basis.  Accordingly, the
program is provided without any warranty whatsoever, whether express,
implied, statutory or otherwise.  The term "warranty" used herein
includes, but is not limited to, any warranty of the quality,
performance, merchantability and fitness for a particular purpose of
the program and the nonexistence of any infringement or violation of
any right of any third party.

Each user of the program will agree and understand, and be deemed to
have agreed and understood, that there is no warranty whatsoever for
the program and, accordingly, the entire risk arising from or
otherwise connected with the program is assumed by the user.

Therefore, neither ICOT, the copyright holder, or any other
organization that participated or was otherwise related to the
development of the program and their respective officials, directors,
officers and other employees shall be held liable for any and all
damages, including, without limitation, general, special, incidental
and consequential damages, arising out of or otherwise in connection
with the use or inability to use the program or any product, material
or result produced or otherwise obtained by using the program,
regardless of whether they have been advised of, or otherwise had
knowledge of, the possibility of such damages at any time during the
project or thereafter.  Each user will be deemed to have agreed to the
foregoing by his or her commencement of use of the program.  The term
"use" as used herein includes, but is not limited to, the use,
modification, copying and distribution of the program and the
production of secondary products from the program.

In the case where the program, whether in its original form or
modified, was distributed or delivered to or received by a user from
any person, organization or entity other than ICOT, unless it makes or
grants independently of ICOT any specific warranty to the user in
writing, such person, organization or entity, will also be exempted
from and not be held liable to the user for any such damages as noted
above as far as the program is concerned.
```

### Okinawa Dictionary (included in Mozc `dictionary_oss`)

```text
Public Domain Dataです。使用・変更・配布に関しては一切の制限をつけません。
商品などに組み込むことも自由に行なってください。すでにいくつかの辞書には沖縄辞書が採用されています。
勝手ながら、沖縄辞書に寄贈された辞書も in the Public Domain 扱いとさせていただきます。
```

---

## 2. SCOWL / English Speller Database (ESDB `rel-2026.02.25`)

- Upstream: `https://github.com/en-wl/wordlist` (`rel-2026.02.25`)
- Extracted wordlists use sizes `<= 60` and spellings `A,B` only (excluding Australian `D`/`AU` and excluding `> 80` UKACD), so only the primary permissive notice applies:

```text
Copyright 2000-2026 by Kevin Atkinson

Permission to use, copy, modify, distribute, and sell any part of SCOWLv2, or
word lists created from it, is hereby granted without fee, provided that the
above copyright notice appears in all copies and that both the above
copyright notice and this notice appear in supporting documentation.  Kevin
Atkinson makes no representations about the suitability of this database for
any purpose.  It is provided "as is" without express or implied warranty.

SCOWL is derived from many sources, most of which are in the Public Domain.
Data from the Corpus of Contemporary American English (COCA) was also used.

All data from COCA comes from 3-gram data that is not freely available;
however, the usage is within the rights given by the NDA that was signed when
purchasing the data.  More information on COCA is available at
https://www.english-corpora.org/coca/.

The primary source of words for SCOWL comes from 12dicts and ENABLE2K.  Both
are in the Public Domain, but Alan Beale <biljir@pobox.com> deserves special
credit as he is the author of 12dicts and a major contributor to ENABLE2K.  In
addition, he gave me an incredible amount of feedback and created a number of
special lists in order to help improve the overall quality of SCOWL.
```

---

## 3. Rust Crate Dependencies (Full `Cargo.lock` Inventory)

All external direct and transitive Rust crates compiled into YAIME (`Cargo.lock`) are permissively licensed (`MIT`, `Apache-2.0`, `Unlicense`, and `Unicode-3.0`). No copyleft (`GPL`, `LGPL`, `AGPL`) crates exist in the dependency graph.

| Crate | Version | Purpose | License | Repository |
| --- | --- | --- | --- | --- |
| `itoa` | `1.0.19` | Fast integer formatting | `MIT OR Apache-2.0` | `https://github.com/dtolnay/itoa` |
| `libc` | `0.2.191` | Raw FFI bindings to platform libc | `MIT OR Apache-2.0` | `https://github.com/rust-lang/libc` |
| `memchr` | `2.8.4` | SIMD-accelerated byte search | `Unlicense OR MIT` | `https://github.com/BurntSushi/memchr` |
| `memmap2` | `0.9.12` | Memory-mapped binary dictionary loading | `MIT OR Apache-2.0` | `https://github.com/RazrFalcon/memmap2-rs` |
| `proc-macro2` | `1.0.107` | Procedural macro shim for derive expansion | `MIT OR Apache-2.0` | `https://github.com/dtolnay/proc-macro2` |
| `quote` | `1.0.47` | Quasi-quoting for procedural macros | `MIT OR Apache-2.0` | `https://github.com/dtolnay/quote` |
| `serde` | `1.0.230` | Serialization framework for config & FFI JSON | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` |
| `serde_core` | `1.0.230` | Core traits for `serde` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` |
| `serde_derive` | `1.0.230` | Derive macros for `serde` | `MIT OR Apache-2.0` | `https://github.com/serde-rs/serde` |
| `serde_json` | `1.0.157` | JSON encoding/decoding | `MIT OR Apache-2.0` | `https://github.com/serde-rs/json` |
| `syn` | `3.0.10` | Rust syntax parser for procedural macros | `MIT OR Apache-2.0` | `https://github.com/dtolnay/syn` |
| `unicode-ident` | `1.0.27` | UAX #31 identifier tables for `syn` | `(MIT OR Apache-2.0) AND Unicode-3.0` | `https://github.com/dtolnay/unicode-ident` |
| `zmij` | `1.0.23` | Fast float-to-string formatting for `serde_json` | `MIT` | `https://github.com/dtolnay/zmij` |

---

## 4. Neural Context Reranker Model (`KazumaNaka/nazuna`)

- Model: `nazuna-xsmall` (`nazuna-xsmall-q8_0.gguf`, GGUF quantized causal reranker; executed offline locally via YAIME's clean-room pure-Rust `yaime-reranker` crate with zero C/C++ or `llama.cpp` runtime dependencies)
- Upstream: `https://huggingface.co/KazumaNaka/nazuna`
- License: **Apache License 2.0**

### Upstream `NOTICE` (Verbatim Attribution Notice)

```text
Nazuna (なずな) — On-Device Japanese IME Bidirectional Context Reranker
Copyright (c) 2026 Kazuma Naka (KazumaProject)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

------------------------------------------------------------------------
Upstream Model Attributions & Modifications
------------------------------------------------------------------------

1. Base Pretrained Weights & Tokenizer:
   - Model: llm-jp/llm-jp-3-150m (https://huggingface.co/llm-jp/llm-jp-3-150m)
   - License: Apache License 2.0
   - Modifications:
     * Vocabulary pruning from 99,584 to 16,000 (XSmall) / 32,000 (Small)
       Japanese SentencePiece Unigram tokens.
     * Depth/embedding adaptation (6-layer tied XSmall 33.4M; 12-layer Small 83.1M).
     * Stage-1 healing and Stage-2/v6 bidirectional PROSE listwise reranker
       continual training with orthography style prefix tags and log-linear
       Viterbi fusion alignment.
     * GGUF quantization (Q4_K_M / Q8_0) with patched llama.cpp `t5` Unigram
       tokenizer metadata.

2. Knowledge Distillation Teacher Models (used during offline training only):
   - llm-jp/llm-jp-3-1.8b (https://huggingface.co/llm-jp/llm-jp-3-1.8b) — Apache License 2.0
   - Qwen/Qwen2.5-7B (https://huggingface.co/Qwen/Qwen2.5-7B) — Apache License 2.0
```

---

## 4.1 GGUF Format & K-Quantization Specification (`ggml` / `llama.cpp`, MIT License)

`yaime-reranker` implements an independent pure-Rust parser and dequantizer/dot-product kernels for the GGUF container format and `Q4_K` / `Q6_K` / `Q8_0` block quantization layouts defined by `ggml` / `llama.cpp`. We acknowledge and include the MIT notice for the `ggml` authors:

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

---

## 5. Windows TSF & Installer Additional Dependencies (`windows/Cargo.lock` & NSIS)

`windows/Cargo.lock` contains **59 external crates total**: the **13 crates** shared with the root workspace (Section 3) plus the **46 Windows-only crates** listed below, along with NSIS installer stubs (`zlib/libpng` license; the optional LZMA compression module in NSIS is under CPL-1.0 per upstream `COPYING`). All crates use permissive licenses (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `BSD-1-Clause`, `0BSD`, `Zlib`).

| Crate | Version | License | Upstream |
| --- | --- | --- | --- |
| `adler2` | `2.0.1` | `0BSD OR MIT OR Apache-2.0` | https://github.com/oyvindln/adler2 |
| `base64` | `0.22.1` | `MIT OR Apache-2.0` | https://github.com/marshallpierce/rust-base64 |
| `base64ct` | `1.6.0` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats/tree/master/base64ct |
| `block-buffer` | `0.10.4` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/utils |
| `cfg-if` | `1.0.5` | `MIT OR Apache-2.0` | https://github.com/rust-lang/cfg-if |
| `const-oid` | `0.9.6` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats/tree/master/const-oid |
| `cpufeatures` | `0.2.17` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/utils |
| `crc32fast` | `1.5.6` | `MIT OR Apache-2.0` | https://github.com/srijs/rust-crc32fast |
| `crypto-common` | `0.1.7` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/traits |
| `curve25519-dalek` | `4.1.3` | `BSD-3-Clause` | https://github.com/dalek-cryptography/curve25519-dalek/tree/main/curve25519-dalek |
| `curve25519-dalek-derive` | `0.1.1` | `MIT/Apache-2.0` | https://github.com/dalek-cryptography/curve25519-dalek |
| `der` | `0.7.10` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats/tree/master/der |
| `digest` | `0.10.7` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/traits |
| `ed25519` | `2.2.3` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/signatures/tree/master/ed25519 |
| `ed25519-dalek` | `2.2.0` | `BSD-3-Clause` | https://github.com/dalek-cryptography/curve25519-dalek/tree/main/ed25519-dalek |
| `fiat-crypto` | `0.2.9` | `MIT OR Apache-2.0 OR BSD-1-Clause` | https://github.com/mit-plv/fiat-crypto |
| `flate2` | `1.1.11` | `MIT OR Apache-2.0` | https://github.com/rust-lang/flate2-rs |
| `generic-array` | `0.14.7` | `MIT` | https://github.com/fizyk20/generic-array |
| `miniz_oxide` | `0.9.1` | `MIT OR Zlib OR Apache-2.0` | https://github.com/Frommi/miniz_oxide/tree/master/miniz_oxide |
| `pkcs8` | `0.10.2` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats/tree/master/pkcs8 |
| `rustc_version` | `0.4.1` | `MIT OR Apache-2.0` | https://github.com/djc/rustc-version-rs |
| `semver` | `1.0.28` | `MIT OR Apache-2.0` | https://github.com/dtolnay/semver |
| `sha2` | `0.10.9` | `MIT OR Apache-2.0` | https://github.com/RustCrypto/hashes |
| `signature` | `2.2.0` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/traits/tree/master/signature |
| `simd-adler32` | `0.3.10` | `MIT` | https://github.com/mcountryman/simd-adler32 |
| `spki` | `0.7.3` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/formats/tree/master/spki |
| `subtle` | `2.6.1` | `BSD-3-Clause` | https://github.com/dalek-cryptography/subtle |
| `syn` | `2.0.119` | `MIT OR Apache-2.0` | https://github.com/dtolnay/syn |
| `typenum` | `1.20.1` | `MIT OR Apache-2.0` | https://github.com/paholg/typenum |
| `version_check` | `0.9.5` | `MIT/Apache-2.0` | https://github.com/SergioBenitez/version_check |
| `windows` | `0.58.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-core` | `0.58.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-implement` | `0.58.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-interface` | `0.58.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-result` | `0.2.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-strings` | `0.1.0` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows-targets` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_aarch64_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnu` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_i686_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnu` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_gnullvm` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `windows_x86_64_msvc` | `0.52.6` | `MIT OR Apache-2.0` | https://github.com/microsoft/windows-rs |
| `zeroize` | `1.8.2` | `Apache-2.0 OR MIT` | https://github.com/RustCrypto/utils |
| Nullsoft Scriptable Install System (NSIS) | `3.x` | `zlib/libpng` (LZMA stub: `CPL-1.0`) | https://nsis.sourceforge.io/Main_Page |

### Rust Crate License Texts

#### MIT License (applicable to MIT-licensed crates)

```text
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

#### Apache License, Version 2.0 (`Apache-2.0`)

```text
                              Apache License
                        Version 2.0, January 2004
                     http://www.apache.org/licenses/

TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

1. Definitions.

   "License" shall mean the terms and conditions for use, reproduction,
   and distribution as defined by Sections 1 through 9 of this document.

   "Licensor" shall mean the copyright owner or entity authorized by
   the copyright owner that is granting the License.

   "Legal Entity" shall mean the union of the acting entity and all
   other entities that control, are controlled by, or are under common
   control with that entity. For the purposes of this definition,
   "control" means (i) the power, direct or indirect, to cause the
   direction or management of such entity, whether by contract or
   otherwise, or (ii) ownership of fifty percent (50%) or more of the
   outstanding shares, or (iii) beneficial ownership of such entity.

   "You" (or "Your") shall mean an individual or Legal Entity
   exercising permissions granted by this License.

   "Source" form shall mean the preferred form for making modifications,
   including but not limited to software source code, documentation
   source, and configuration files.

   "Object" form shall mean any form resulting from mechanical
   transformation or translation of a Source form, including but
   not limited to compiled object code, generated documentation,
   and conversions to other media types.

   "Work" shall mean the work of authorship, whether in Source or
   Object form, made available under the License, as indicated by a
   copyright notice that is included in or attached to the work
   (an example is provided in the Appendix below).

   "Derivative Works" shall mean any work, whether in Source or Object
   form, that is based on (or derived from) the Work and for which the
   editorial revisions, annotations, elaborations, or other modifications
   represent, as a whole, an original work of authorship. For the purposes
   of this License, Derivative Works shall not include works that remain
   separable from, or merely link (or bind by name) to the interfaces of,
   the Work and Derivative Works thereof.

   "Contribution" shall mean any work of authorship, including
   the original version of the Work and any modifications or additions
   to that Work or Derivative Works thereof, that is intentionally
   submitted to Licensor for inclusion in the Work by the copyright owner
   or by an individual or Legal Entity authorized to submit on behalf of
   the copyright owner. For the purposes of this definition, "submitted"
   means any form of electronic, verbal, or written communication sent
   to the Licensor or its representatives, including but not limited to
   communication on electronic mailing lists, source code control systems,
   and issue tracking systems that are managed by, or on behalf of, the
   Licensor for the purpose of discussing and improving the Work, but
   excluding communication that is conspicuously marked or otherwise
   designated in writing by the copyright owner as "Not a Contribution."

   "Contributor" shall mean Licensor and any individual or Legal Entity
   on behalf of whom a Contribution has been received by Licensor and
   subsequently incorporated within the Work.

2. Grant of Copyright License. Subject to the terms and conditions of
   this License, each Contributor hereby grants to You a perpetual,
   worldwide, non-exclusive, no-charge, royalty-free, irrevocable
   copyright license to reproduce, prepare Derivative Works of,
   publicly display, publicly perform, sublicense, and distribute the
   Work and such Derivative Works in Source or Object form.

3. Grant of Patent License. Subject to the terms and conditions of
   this License, each Contributor hereby grants to You a perpetual,
   worldwide, non-exclusive, no-charge, royalty-free, irrevocable
   (except as stated in this section) patent license to make, have made,
   use, offer to sell, sell, import, and otherwise transfer the Work,
   where such license applies only to those patent claims licensable
   by such Contributor that are necessarily infringed by their
   Contribution(s) alone or by combination of their Contribution(s)
   with the Work to which such Contribution(s) was submitted. If You
   institute patent litigation against any entity (including a
   cross-claim or counterclaim in a lawsuit) alleging that the Work
   or a Contribution incorporated within the Work constitutes direct
   or contributory patent infringement, then any patent licenses
   granted to You under this License for that Work shall terminate
   as of the date such litigation is filed.

4. Redistribution. You may reproduce and distribute copies of the
   Work or Derivative Works thereof in any medium, with or without
   modifications, and in Source or Object form, provided that You
   meet the following conditions:

   (a) You must give any other recipients of the Work or
       Derivative Works a copy of this License; and

   (b) You must cause any modified files to carry prominent notices
       stating that You changed the files; and

   (c) You must retain, in the Source form of any Derivative Works
       that You distribute, all copyright, patent, trademark, and
       attribution notices from the Source form of the Work,
       excluding those notices that do not pertain to any part of
       the Derivative Works; and

   (d) If the Work includes a "NOTICE" text file as part of its
       distribution, then any Derivative Works that You distribute must
       include a readable copy of the attribution notices contained
       within such NOTICE file, excluding those notices that do not
       pertain to any part of the Derivative Works, in at least one
       of the following places: within a NOTICE text file distributed
       as part of the Derivative Works; within the Source form or
       documentation, if provided along with the Derivative Works; or,
       within a display generated by the Derivative Works, if and
       wherever such third-party notices normally appear. The contents
       of the NOTICE file are for informational purposes only and
       do not modify the License. You may add Your own attribution
       notices within Derivative Works that You distribute, alongside
       or as an addendum to the NOTICE text from the Work, provided
       that such additional attribution notices cannot be construed
       as modifying the License.

   You may add Your own copyright statement to Your modifications and
   may provide additional or different license terms and conditions
   for use, reproduction, or distribution of Your modifications, or
   for any such Derivative Works as a whole, provided Your use,
   reproduction, and distribution of the Work otherwise complies with
   the conditions stated in this License.

5. Submission of Contributions. Unless You explicitly state otherwise,
   any Contribution intentionally submitted for inclusion in the Work
   by You to the Licensor shall be under the terms and conditions of
   this License, without any additional terms or conditions.
   Notwithstanding the above, nothing herein shall supersede or modify
   the terms of any separate license agreement you may have executed
   with Licensor regarding such Contributions.

6. Trademarks. This License does not grant permission to use the trade
   names, trademarks, service marks, or product names of the Licensor,
   except as required for reasonable and customary use in describing the
   origin of the Work and reproducing the content of the NOTICE file.

7. Disclaimer of Warranty. Unless required by applicable law or
   agreed to in writing, Licensor provides the Work (and each
   Contributor provides its Contributions) on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
   implied, including, without limitation, any warranties or conditions
   of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
   PARTICULAR PURPOSE. You are solely responsible for determining the
   appropriateness of using or redistributing the Work and assume any
   risks associated with Your exercise of permissions under this License.

8. Limitation of Liability. In no event and under no legal theory,
   whether in tort (including negligence), contract, or otherwise,
   unless required by applicable law (such as deliberate and grossly
   negligent acts) or agreed to in writing, shall any Contributor be
   liable to You for damages, including any direct, indirect, special,
   incidental, or consequential damages of any character arising as a
   result of this License or out of the use or inability to use the
   Work (including but not limited to damages for loss of goodwill,
   work stoppage, computer failure or malfunction, or any and all
   other commercial damages or losses), even if such Contributor
   has been advised of the possibility of such damages.

9. Accepting Warranty or Additional Liability. While redistributing
   the Work or Derivative Works thereof, You may choose to offer,
   and charge a fee for, acceptance of support, warranty, indemnity,
   or other liability obligations and/or rights consistent with this
   License. However, in accepting such obligations, You may act only
   on Your own behalf and on Your sole responsibility, not on behalf
   of any other Contributor, and only if You agree to indemnify,
   defend, and hold each Contributor harmless for any liability
   incurred by, or claims asserted against, such Contributor by reason
   of your accepting any such warranty or additional liability.

END OF TERMS AND CONDITIONS
```

#### The Unlicense (`memchr`)

```text
This is free and unencumbered software released into the public domain.

Anyone is free to copy, modify, publish, use, compile, sell, or
distribute this software, either in source code form or as a compiled
binary, for any purpose, commercial or non-commercial, and by any
means.

In jurisdictions that recognize copyright laws, the author or authors
of this software dedicate any and all copyright interest in the
software to the public domain. We make this dedication for the benefit
of the public at large and to the detriment of our heirs and
successors. We intend this dedication to be an overt act of
relinquishment in perpetuity of all present and future rights to this
software under copyright law.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.

For more information, please refer to <http://unlicense.org/>
```

#### Unicode License v3 (`Unicode-3.0`, `unicode-ident`)

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

---

### Verbatim BSD-3-Clause License Texts (Windows Cryptography Crates)

#### `ed25519-dalek` `2.2.0` (`BSD-3-Clause`)

```text
Copyright (c) 2017-2019 isis agora lovecruft. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### `curve25519-dalek` `4.1.3` (`BSD-3-Clause`, including derived Go ed25519 notice)

```text
Copyright (c) 2016-2021 isis agora lovecruft. All rights reserved.
Copyright (c) 2016-2021 Henry de Valence. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE. 

========================================================================

Portions of curve25519-dalek were originally derived from Adam Langley's
Go ed25519 implementation, found at <https://github.com/agl/ed25519/>,
under the following licence:

========================================================================

Copyright (c) 2012 The Go Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * Neither the name of Google Inc. nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### `subtle` `2.6.1` (`BSD-3-Clause`)

```text
Copyright (c) 2016-2017 Isis Agora Lovecruft, Henry de Valence. All rights reserved.
Copyright (c) 2016-2024 Isis Agora Lovecruft. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1. Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### Verbatim MIT-Only Crate Notices

#### `zmij` `1.0.23` (`MIT`)

```text
Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.
```

#### `generic-array` `0.14.7` (`MIT`)

```text
The MIT License (MIT)

Copyright (c) 2015 Bartłomiej Kamiński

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

#### `simd-adler32` `0.3.10` (`MIT`)

```text
MIT License

Copyright (c) [2021] [Marvin Countryman]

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

### NSIS `zlib/libpng` License

```text
Copyright (C) 1999-2026 Contributors

This software is provided 'as-is', without any express or implied warranty.
In no event will the authors be held liable for any damages arising from the
use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it freely,
subject to the following restrictions:

  1. The origin of this software must not be misrepresented; you must not
     claim that you wrote the original software. If you use this software in
     a product, an acknowledgment in the product documentation would be
     appreciated but is not required.

  2. Altered source versions must be plainly marked as such, and must not be
     misrepresented as being the original software.

  3. This notice may not be removed or altered from any source distribution.
```

---

## 6. Neural Kana-to-Kanji Converter Training Pipeline & Acknowledgments

YAIME's neural Kana-to-Kanji training pipeline (`training/neural_converter/`) supports two separate model tracks without third-party IME model weights or commercial LLM API outputs: a permissive baseline track (`ODC-By 1.0`, `CC-BY 4.0`, `Apache-2.0`) and a separately tagged Wikipedia-augmented track (`CC-BY-SA 4.0`; core engine source code remains `Apache-2.0`).

### Shipped v0.7.0 Model Datasets (`yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf`)

| Component | Upstream Project / Dataset | License | Usage in YAIME |
|---|---|---|---|
| **Japanese Web Corpus** | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`jpn_Jpan`) | **ODC-By 1.0** | Base training sentences (Wikimedia/Wikipedia domains excluded) |
| **Literature Corpus** | [`globis-university/aozorabunko-clean`](https://huggingface.co/datasets/globis-university/aozorabunko-clean) | **CC-BY 4.0** | Modern-orthography (`新字新仮名`) public-domain Japanese works |
| **Japanese Wikipedia (SA Track)** | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ja`) | **CC-BY-SA 4.0** | Proper-noun coverage for `CC-BY-SA 4.0` weights (shipped with `models/ATTRIBUTION.md` and `models/LICENSE-CC-BY-SA-4.0.txt`) |

### Additional Datasets & Tooling Supported by `training/neural_converter/` (Not Included in v0.7.0 Shipped Weights)

| Component | Upstream Project / Dataset | License | Role |
|---|---|---|---|
| **FineWeb2-HQ Corpus** | [`epfml/FineWeb2-HQ`](https://huggingface.co/datasets/epfml/FineWeb2-HQ) (`jpn_Jpan`) | **ODC-By 1.0** | Optional high-quality web text subset |
| **FineWeb2-Edu Japanese** | [`hotchpotch/fineweb-2-edu-japanese`](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese) | **ODC-By 1.0** | Optional educational web text subset |
| **Japanese Statutes** | [`nlp-waseda/e_gov`](https://huggingface.co/datasets/nlp-waseda/e_gov) (Digital Agency PDL1.0 compatible) | **CC-BY 4.0** | Optional modern legal prose |
| **MDN Web Docs Japanese (SA Track)** | [`mdn/translated-content`](https://github.com/mdn/translated-content) (`files/ja`; code samples `CC0`) | **CC-BY-SA 2.5 → 4.0** | Optional technical prose (markdown/code stripped) |
| **Morphological Analyzer** | [`SudachiPy`](https://github.com/WorksApplications/Sudachi) / [`SudachiDict`](https://github.com/WorksApplications/SudachiDict) | **Apache-2.0** | Training-time reading extraction (not bundled in binaries) |
| **Tokenizer** | [`SentencePiece`](https://github.com/google/sentencepiece) (Google LLC) | **Apache-2.0** | Unigram subword tokenizer trained on YAIME's corpus |
| **Deep Learning Framework** | PyTorch | **BSD-3-Clause** | Model training and export pipeline |
| **ML Libraries** | Hugging Face `transformers` / `datasets` / `safetensors` | **Apache-2.0** | Dataset streaming, training, and safetensors serialization |

### Related Projects & Acknowledgments

YAIME's design and direction were heavily inspired by [azooKey](https://azookey.com/) ([Zenzai](https://github.com/azooKey/AzooKeyKanaKanjiConverter) / [Nagamochi](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2)) for compact on-device neural Kana-to-Kanji conversion and [Meltype](https://meltype.moe/) for seamless Japanese/English typing. We are deeply grateful to their creators for building and sharing such inspiring work.

- **Google Japanese Input / Mozc** — https://github.com/google/mozc
- **azooKey** — https://azookey.com/ / https://github.com/azooKey/azooKey-Desktop
- **Zenzai** (`AzooKeyKanaKanjiConverter` / `Miwa-Keita`) — https://github.com/azooKey/AzooKeyKanaKanjiConverter / https://huggingface.co/Miwa-Keita
- **Nagamochi** (`Miwa-Keita/nagamochi-v1-stage2`, RWKV-7 history-learning neural Kana-to-Kanji model) — https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2
- **Meltype** — https://meltype.moe/
- **Nazuna** (`KazumaNaka/nazuna`, unmodified Apache-2.0 context reranker) — https://huggingface.co/KazumaNaka/nazuna
- **SKK / macSKK / AquaSKK / CorvusSKK** — https://github.com/skk-dev/ddskk / https://github.com/mtgto/macSKK / https://github.com/codefirst/aquaskk / https://github.com/nathancorvussolis/corvusskk
- **ATOK** (JustSystems) — https://www.atok.com/
- **Apple Japanese Input** — https://support.apple.com/guide/japanese-input-method/welcome/mac
- **SymSpell** (Wolf Garbe, distance-1 deletion-neighborhood algorithm reference) — https://github.com/wolfgarbe/SymSpell
- **ggml / llama.cpp** — https://github.com/ggml-org/ggml / https://github.com/ggml-org/llama.cpp

YAIME is an independent implementation and is not affiliated with or endorsed by the projects or organizations above. No proprietary or GPL/copyleft source code (including GPL SKK implementations) or external IME neural model weights/datasets are reused, with the explicit exception of the unmodified Apache-2.0 `KazumaNaka/nazuna` reranker noted in Section 4.
