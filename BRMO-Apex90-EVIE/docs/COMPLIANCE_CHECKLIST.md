# Competition compliance checklist

Status date: 2026-12-12. See `HUTTER_RULES_2026-12-12.md` for sourced details.

- [x] Official record/pending queue and resource rules verified
- [x] Total-size accounting rule documented; weights counted twice when in both binaries
- [x] Exact reconstruction and SHA-256 verification in prototype/native engines
- [x] Malformed archive rejection tests
- [x] No network dependency in implemented compressors
- [x] No uncounted dictionary in Hieromath container accounting
- [ ] Full enwik9 identity/hash verification on the actual dataset
- [ ] Packaged compressor + self-extracting archive measured as official score S
- [ ] Runtime/RAM/temp-disk measured under official-equivalent limits
- [ ] External-corpus pretraining eligibility decision
- [ ] OSI license/public-source disclosure decision by Anthony
- [ ] GPL separation/clean-room review for any cmix-family reuse
- [ ] Submission email, algorithm document, timings, machine/Geekbench data
