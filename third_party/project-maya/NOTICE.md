# Project Maya (maya-ds4), DeepSeek-V4.1 engine

The files under `src/dsv41/`, `include/strata/dsv41/`, `tests/dsv41/` and `tools/dsv41/` come from
https://github.com/mw00/project-maya (release v1.1.17, commit 8d9a9b5d), its DeepSeek engine `src/ds4`, `tests/ds4_*`,
`tools/ds4` and the kernel sources it builds on (`exl3`, `sampler`). Project Maya is itself built on Strata.

Copyright (c) 2026 Peasant Smith (mw00) and the Project Maya contributors, including needmorevram.
MIT License, the full text is in `LICENSE` beside this file. The notice stays with every copy.

Changes made while porting into Strata are listed in the git history of the `src/dsv41` directory
(the first commit of each file is the unmodified upstream copy).

Later changes taken from Project Maya releases v1.1.18 to v1.1.26 (the same approach re-written onto Strata's engine,
for example the long-prompt layer skip, the thinking budget, conversation slots) are covered by the same copyright
and permission notice, in `LICENSE` beside this file.

# Project Maya, GLM-5.3-Flash engine (engines/glm53)

The files under `engines/glm53/` come from https://github.com/mw00/project-maya (release v1.2.11, commit f509cbac):
its GLM engine (`include/maya`, `src/{core,kernels,prefill,program,platform,spec,ngram,plan,artifact}`, two headers
of `src/mm3` and `src/ds4` they include, `cmake/glm_dsa*`, the packer in `tools/`, `data/expert-profile-glm.bin`)
and `serve/glm5_chat_template.jinja`. Copyright (c) 2026 Peasant Smith and the Project Maya contributors, MIT License
(`engines/glm53/LICENSE`, also `LICENSE` beside this file). The Qwen4 MoE engine of Project Maya (Maya Attribution
License) is not part of this copy.
