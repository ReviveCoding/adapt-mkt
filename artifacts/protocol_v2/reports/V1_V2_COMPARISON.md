# Protocol-v1 and Protocol-v2 Identity Comparison

| Field | Protocol v1 | Protocol v2 |
|---|---|---|
| Identity | `5994d1b120292d338385184039d4c3e4477b96fdd2f7fc632d93785af7892efd` | `06227e08be9d07991750bc524d19db74cd139366f36491ce2ce5f8d08d567113` |
| Freeze tag | `protocol-freeze-v1` | `protocol-freeze-v2-recovery-3` (prior v2 tags retained) |
| Result | Valid `TERMINAL_FAILURE` | `PASS` recovery program |
| Covariance | Terminal E07 SVD failure retained | PSD-qualified symmetric factorization |
| Meridian | Null parser failure retained | Nullable-safe; locked `non_promotable` |
| GeoLift | Console parser failure retained | Structured R-to-JSON contract |
| BSSA vs C5 | Valid negative result retained | Locked estimate `-129.090`; selected `C5_certainty_equivalent_mpc` |

The rows are separate protocol identities. Protocol v2 does not repair, rescore, or supersede any
protocol-v1 locked artifact.
