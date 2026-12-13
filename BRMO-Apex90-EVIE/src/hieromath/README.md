# Hieromath structural compression

Status: implemented and ablated (2026-12-12). Exact reversible
transform in `transform.py`; pipeline in `../transforms/pipeline.py`.
No lossy substitution. All dictionary/metadata bytes are stored in
the container and counted.

## Components

- **Markup**: XML tags, wiki `[[ ]]` / `{{ }}` / table markers,
  entities, heading runs, refs → dynamic dictionary references.
- **Words**: frequent ASCII words → dynamic dictionary references.
  Dictionary stores the lowercase form; a case code restores
  lower / Capitalized / UPPER exactly. Mixed-case words stay literal.
- **Case**: Capitalized/UPPER non-dictionary words → case code +
  lowercase bytes.
- **Numbers**: digit runs delta-coded against the previous number
  with field width preserved (leading zeros restored); ISO dates and
  timestamps delta-coded in days/seconds.
- **Templates**: repeated template/attribute heads (`{{cite web|`,
  `<ref name="`, `[[Category|`) → dynamic dictionary references.

Container: magic, flags, original length, SHA-256, three counted
dictionaries, token stream (0x00 escape opcodes). Decoding verifies
length and SHA-256 and rejects malformed containers.

## Ablation verdict (evidence/hieromath-ablation.json)

Against apex90 order-2 + match on raw bytes, total archive size
(dictionary + metadata inside the archive):

- Synthetic XML/wiki (90,381 B): baseline 20,366 B. Words-only
  18,511 B (−9.11%); all components 19,293 B (−5.27%);
  all-minus-numbers best at 18,451 B (−9.40%). Markup-only −0.56%.
- Numbers/timestamps **hurt everywhere** (+0.33% to +4.38% alone):
  delta varints destroy digit predictability and match structure
  that PPM+match already exploits. Case-only also hurts everywhere.
  Templates are neutral-to-slightly-negative.
- Multilingual, repetitive, random, and real local text: every
  transform config is worse than baseline (+0.2% to +53.5%; the
  repetitive case is tiny in absolute bytes, 157 → 241 B).

Conclusion: retain the word dictionary (and possibly markup) as a
candidate for wiki-shaped corpora, gated by corpus-level selection;
do not enable numbers/case/templates by default. These are
generated/local corpora, not enwik9 results. A stronger downstream
model (native engine, EVIE-CE) may change the verdict and requires
re-ablation.
