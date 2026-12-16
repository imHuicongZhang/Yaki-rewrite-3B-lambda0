# Notices

- `vendor/nanotron_f9dee35d/` holds files from the 3B Nanotron training repository (commit f9dee35d), which is Apache License 2.0. The license is in `vendor/nanotron_f9dee35d/LICENSE`.
- `vendor/kys3b_c593e44/` is the production rewriting code of the Know Your Sources 3B experiment (`imHuicongZhang/rewrite-3B`, `01_data`, commit c593e44), copied verbatim by the same authors. `vendor/PROVENANCE.json` holds per-file sha256 and git blob ids.
- The prompt files are the paper's production prompts. Per the paper (§5.2 and Appendix C), they are the Nemotron-CC Wikipedia-style rephrasing and distill prompts, based on templates released in the FinePhrase repository. Their byte-level provenance (copies of the 1.5B production set, with md5s) is in `vendor/kys3b_c593e44/prompts/PROVENANCE.md`.
- Model: Qwen/Qwen2.5-7B-Instruct (Apache-2.0), downloaded at run time. Tokenizer: Llama 2 (Llama 2 Community License), shipped in the input dataset with its notice.
