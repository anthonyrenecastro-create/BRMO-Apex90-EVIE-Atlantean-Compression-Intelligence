# Hutter Prize rules and competitive state — verified 2026-12-12

Prepared for Anthony's BRMO Apex90 directive. Primary sources: the official Hutter Prize rules/FAQ (prize.hutter1.net), Matt Mahoney's Large Text Compression Benchmark (LTCB, updated 2026-12-09; Mahoney is a prize committee member and the rules incorporate his benchmark), and the leading entrants' own repositories. No enwik9 download, spending, contact, or publication was performed.

## Bottom line

- **Awarded record L = 100,424,672 bytes**, Vladimir Ivanov, `fx2-cmix-transformer`, submitted 2026-07-24, awarded 2026-09-30 (archive9 96,996,198 + compressor 3,428,474). LTCB entry, corroborated by cmix-neif repositories.
- **But the pending queue is far below that.** Submissions are dealt with in submission order. Pending Hutter submissions listed by LTCB as of 2026-12-09 include cmix-neif 2.0 (S = 93,388,956, 2026-10-30) and cmix-neif-brainfreeze 1.0 (S = 92,377,889, 2026-12-08). If the queue is accepted in order, the effective record to beat next is **92,377,889**, not 100,424,672.
- **<90,000,000 combined S** beats the awarded record by >10.38% and beats even the best pending S (92,377,889) by >2.57% — clearing the 1% eligibility increment against either. **<85,000,000** beats awarded by >15.36% and best pending by >7.99%.
- Critical distinction: the LTCB headline number (88,866,386 for brainfreeze) is archive-only. Hutter S adds the compressor, so brainfreeze S = 92,377,889. Apex90's <90M target must be **S**, not archive size; archive-only <90M already exists.

## Official rules (prize.hutter1.net/hrules.htm, read 2026-12-12)

Note: the rules page banner still says "current record of about 116MB" — stale since before the 2026 awards. The rule text itself is the operative source; record figures come from LTCB/entrant records below.

### Score definition

- Standard form: publish compressor `comp9.exe` that outputs self-extracting `archive9.exe` from enwik9; running archive9 with no input must reproduce data9 identical to enwik9 (10^9 bytes).
  **S = length(comp9.exe/zip) + length(archive9.exe)**, plus length of any necessary command-line options for execution or compilation.
- Alternative form: compressor `comp9a.exe` producing `archive9.bhm` plus decompressor `decomp9.exe`:
  **S = length(comp9a) + 2×length(decomp9) + length(archive9.bhm)** (2× reduces to 1× if comp9a = decomp9).
- Consequence: anything shipped in both compressor and archive (e.g., pretrained weights, dictionaries) is counted **twice**. cmix-neif 1.0 states this explicitly for its 3,716,667-byte weight container.
- Source-zip substitution: instead of an executable X.exe, a zip of source + makefile that builds X.exe may be submitted; C++, Python, Assembler accepted, other languages by committee discretion. (Entrants in practice submit packed executables; source is separately required, see below.)

### Eligibility increment and award

- Award = Z×(L−S)/L with Z = 500,000€, L = previous record S. **Minimum award is 1% of Z (5,000€)**, i.e. S must improve on L by at least 1%: S ≤ 0.99·L.
  - Against awarded L = 100,424,672: S ≤ 99,420,425.
  - Against best pending S = 92,377,889 (if accepted first): S ≤ 91,454,110.
- Contributions are dealt with **in order of submission**; at least 30 days public comment/verification before award; if an author breaks their own record within 30 days the older submission is withdrawn.
- A submission missing the 1% criterion is ignored and does not lower L.
- Prize fund Z is not reduced by awards. Payment is not legally enforceable; Marcus Hutter makes the final decision on recognition, award, and amount. Rules may change at any time without notice.

### Runtime / RAM / storage / CPU

- Each program (compressor and decompressor separately) must run in **less than 70,000/T hours**, where T is the machine's Geekbench 5 score, using **at most 10 GB RAM** and **100 GB HDD** for temporary files. **No GPU usage** at run time.
- Official FAQ clarifies: **single CPU core**, no GPU; development/training on other architectures is allowed ("contestants are welcome to develop their own algorithms on whatever architecture they like"), but the submitted programs run single-core CPU.
- Reference test machines (as of 2021, may change without notice): Lenovo i7-1165G7, T≈1427 (1 core) → limit ≈49.05 h; AMD Ryzen 7 3.6 GHz, T=1310 (1 core) → limit ≈53.44 h. So design target: each of compression and decompression ≲49–54 h on one core, ≤10 GB RAM (entrants treat this as 10 GiB; cmix-neif reports 9.75 GiB peak RSS), ≤100 GB temp disk.
- Uncertainty: the FAQ contains an older inconsistent figure ("500'000/T hours", ~100 h framing). The rules page (70,000/T) and all 2026 entrants (e.g. brainfreeze: limit 54.18 h at GB5=1292; cmix-neif 2.0: 54.52 h at T=1284) use 70,000/T with single-core T. Use 70,000/T.

### Platform and self-containment

- Programs must be Windows or Linux x86 (32- or 64-bit) executables, run without additional installations; standard libraries (e.g. file I/O) allowed.
- **Programs must run without input from other sources (files, network, dictionaries, etc.)** beyond enwik9/archive input. Decompressors secretly receiving outside information are forbidden; the solution must reflect the spirit of the contest.
- Therefore: model weights, dictionaries, article-order data, and any other knowledge must be **embedded in the counted bytes** (and count twice if in both compressor and archive). No external data at run time.
- Offline pretraining is established practice and was awarded: fx2-cmix-transformer's 6M-parameter transformer was pretrained on enwik9 on 8 RTX 5090 GPUs for 26 hours, shipped frozen in both binaries, CPU-only at run time. The rules do not expressly forbid pretraining on external corpora, but any resulting knowledge must be carried in counted bytes, source must be disclosed (below), and committee discretion/spirit clause applies — treat external-corpus pretraining as **unverified eligibility**, enwik9 pretraining as **proven eligible**.
- Compressors may be tuned specifically to enwik9 and may reject/fail on any other input. Only the submitted version/options combination is eligible.

### Submission package and source disclosure

Email to the three committee addresses listed on the rules page (Matt Mahoney, Jim Bowery, Marcus Hutter — addresses on the official page; not reproduced here to avoid stale-contact risk) with a numbered list:
1. Direct link to self-extracting archive9.exe (or decomp9.exe + archive9.bhm).
2. Single-line execution instruction (long/complicated instructions inadmissible).
3. Program names, version, options.
4. Sizes of (de)comp9(a) and archive9.
5. Approximate (de)compression time and max RAM/HDD used.
6. Test machine description (CPU, RAM, OS, Geekbench 5 score).
7. Download links for executables (or zipped source) **and well-documented source code under an OSI-approved license**, plus all other relevant files.
8. Document explaining the algorithmic ideas and inner working.
9. Usage/compilation instructions.
10. Any additional information.

- Programs/data must be available on the Internet for free download and testing.
- **Documented source code must be publicly available under an OSI-approved license before prize money is paid.** FAQ: any OSI license acceptable; preference order Unlicense > MIT > Apache > Mozilla > GNU, but all acceptable. Contributors may copyright/patent, provided non-commercial use (in particular by future contestants) is not restricted.
- Implication for Axiom Zeta: a Hutter submission forces public OSI-licensed disclosure of the submitted compressor's source. Proprietary BRMO/EVIE/pVRAM mathematics cannot both stay secret and be submitted; disclosure decision is separate and requires Anthony's explicit approval (per directive §13–14).
- Committee members are not eligible for prize money. Multiple authors must agree prize division in advance.

## enwik9 identity

- First 1,000,000,000 bytes (10^9, not 2^30) of `enwiki-20060303-pages-articles.xml`, the 2006-03-03 English Wikipedia XML dump; UTF-8 XML.
- Mahoney's test-data page (official benchmark source) gives: size 1,000,000,000; **MD5 e206c3450ac99950df65bf70ef61a12d**; **SHA-1 2996e86fb978f93cca8f566cc56998923e7fe581**. No official SHA-256 on the Hutter/Mahoney pages found.
- Entrant repositories consistently use **SHA-256 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc** for enwik9 (cmix-neif 1.0/2.0, cmix-lex, ex-girlfriend, others). Treat as de facto standard, not officially published by the prize.

## Current competitive state (LTCB, updated 2026-12-09)

LTCB ranks by archive + zipped decompressor (self-extracting archive counts decompressor as 0), **not** Hutter S. Hutter S figures below are from LTCB program notes / entrant repos.

Awarded Hutter records (2026): cmix-lex (Marcouch & Orav, submitted 2026-06-26), cmix-obias (Freelan, 2026-07-19; S ≈ 108,469,823 from archive 108,009,834 + compressor 459,989), fx2-cmix-transformer (Ivanov, 2026-07-24; **S = 100,424,672**). All three awarded 2026-09-30 per LTCB/entrant records.

Pending / not-yet-awarded Hutter submissions (submission order, S):
- zmix 1.0 (Byrne, 2026-09-14): S = 99,312,424 — pending, in committee testing.
- cmix-lex-transformer lexth11c (Patel, 2026-09-27): S = 99,313,750 — pending. (Note: barely above zmix; 1% rule applies against L at its turn.)
- cmix-neif 1.0 (Wölk, 2026-10-05): S = 95,914,051 — pending.
- cmix-neif-beehive (Malinovskii, 2026-10-23): S = 94,705,591 — pending.
- cmix-neif 2.0 (Wölk, 2026-10-30): S = 93,388,956 — pending, stated valid.
- cmix-neif-brainfreeze 1.0 (Leff, 2026-12-08): archive 88,866,386 + compressor 3,511,503 = **S = 92,377,889** — pending; 51.84 h / 52.28 h, 9.69 GiB, within limits at GB5=1292.

Not eligible / not candidates despite small archives (resource limits or <1%): ex-girlfriend 2.0 (archive 88,983,124; S = 93,040,255; exceeds time/memory), cmix-views 1.0 (90,515,901; exceeds limits), fx2-cmix-t2 (96,174,571; not eligible, reason unstated on LTCB), makimono, fractal-zip, rata-cmix, fx-deepmix, cmix-wolf-p14.

Uncertainties: pending submissions may fail verification, be withdrawn, or be ruled ineligible; L for a future Apex90 submission depends on which pending entries are accepted before it and in what order. The official prize page had not been updated with 2026 records when read (rules banner still ~116 MB); awarded-record figure rests on LTCB (committee member) plus multiple entrant repos agreeing on L = 100,424,672.

## Leading compressors: licenses and reuse eligibility

- **cmix** (Byron Knoll): GPL-3.0 (GitHub repo byronknoll/cmix, COPYING file; LTCB: "free, open source (GPL)"). v21 (2024-09) archive 107,963,380 + 281,387 decompressor zip on LTCB; uses ~31 GB RAM in standard form — not Hutter-eligible as-is.
- **fx2-cmix-transformer** (Ivanov): **GPL-3.0** (github.com/astOwOlfo/fx2-cmix-transformer-v1, LICENSE file). Awarded; source public per rules.
- **cmix-neif 1.0 / 2.0** (Wölk): **GPL-3.0** (github.com/marwoelk/cmix-neif-1.0, cmix-neif-2.0). Pending submissions.
- **cmix-neif-brainfreeze** (Leff): **GPL-3.0** (github.com/RileyLeff/cmix-neif-brainfreeze; weights/checkpoints also GPL-3.0 on Hugging Face). Pending.
- Lineage: cmix → fx-cmix → fx2-cmix (Orav & Knoll) → cmix-lex (Marcouch) → cmix-neif / brainfreeze, with transformer inference from fx2-cmix-transformer. All GPL-3.0 family.
- Reuse consequence: building Apex90 on cmix/fx2-cmix-transformer/cmix-neif code or weights is legally reusable **only under GPL-3.0 copyleft** — distributed derivative source must be GPL-3.0 with attribution/notices preserved. That is compatible with the Hutter OSI-source requirement, but incompatible with keeping derivative code proprietary. A proprietary Axiom Zeta engine must be clean-room/independent of GPL code and weights, or the GPL parts must be isolated with legal review. Model-weight licensing follows the repos' GPL-3.0 statements; verify NOTICE/attribution files before any reuse. This is a licensing summary, not legal advice.

## What this means for Apex90 targets

- Gate arithmetic (S, combined): awarded L 100,424,672 → 1% threshold 99,420,425. Best pending 92,377,889 → next 1% threshold 91,454,110. Directive target <90,000,000 clears both; stretch <85,000,000 clears both by wide margins. But by the time Apex90 could submit, L may be lower still — the moving target is the pending queue, roughly −1% per accepted step.
- Budget reality: leading S ≈ 92.4M = archive 88.87M + compressor 3.51M, with ~3.22M of packed weights counted in both. To reach S < 90M Apex90 needs archive + compressor under 90M total — e.g. archive ≲86.5M with a 3.5M compressor, or equivalent trade-off. Archive-only <90M is already achieved by others and proves nothing for the prize.
- Resource envelope to design for: single CPU core, no GPU at run time, each direction <70,000/T hours (≈49 h at T=1427), ≤10 GB RAM, ≤100 GB temp disk, Windows/Linux x86-64, self-contained, exact reconstruction.
- Disclosure: submission requires public OSI-licensed documented source + algorithm writeup + free download, ≥30 days public comment. Separate Anthony decision required before any proprietary mathematics is disclosed.

## Sources

- Official rules: http://prize.hutter1.net/hrules.htm
- Official FAQ: http://prize.hutter1.net/hfaq.htm
- Prize home: http://prize.hutter1.net/index.htm
- LTCB (Mahoney, updated 2026-12-09): https://mattmahoney.net/dc/text.html
- Test data identity/hashes: https://mattmahoney.net/dc/textdata.html
- fx2-cmix-transformer repo (GPL-3.0): https://github.com/astOwOlfo/fx2-cmix-transformer-v1/
- cmix-neif 1.0 (GPL-3.0): https://github.com/marwoelk/cmix-neif-1.0
- cmix-neif 2.0 (GPL-3.0): https://github.com/marwoelk/cmix-neif-2.0
- cmix-neif-brainfreeze (GPL-3.0): https://github.com/RileyLeff/cmix-neif-brainfreeze
- cmix (GPL-3.0): https://github.com/byronknoll/cmix (via LTCB description and repo license metadata)
