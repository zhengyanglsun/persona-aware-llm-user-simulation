# Live deviation log

> Every departure from Park 2025 LAUS is recorded here with rationale and estimated impact.
> Entries are append-only during Phase 1; status moves from `open` → `resolved` once the chosen default has been implemented and the implementation-assumption row in `implementation_assumptions.md` reflects the final choice.
>
> Naming rule: until all entries are `resolved` and the gate passes, the system is called **"a paper-based independent reproduction attempt of Park 2025 LAUS."**

## Entry template

```
### D-NNN  <short title>
- **Date opened:** YYYY-MM-DD
- **Assumption ID:** A01 .. A66 (matches implementation_assumptions.md)
- **Park reference:** §X.Y / Table Z / Figure N (or "not stated")
- **Chosen default:** ...
- **Plausible alternatives:** ...
- **Expected impact on MRR / nDCG:** small / medium / large
- **Robustness sweep planned:** yes (Layer-6) / no
- **Rationale:** ...
- **Status:** open / resolved
- **Resolved by:** run_id / config_sha / commit_sha
```

## Entries

(none yet — entries are added as each assumption is locked in code)
