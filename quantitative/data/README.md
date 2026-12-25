# Data

| File | Contents |
| --- | --- |
| `full_cohort_case_level_with_splits.csv.gz` | Supplied case ledger with outcomes and split assignments |
| `yearly_split_assignments.csv.gz` | Original yearly split assignments |

The scripts preserve the ledger’s row order when constructing medication matrices. The ledger contains report identifiers. Handle it with the team’s sharing permissions in mind.

The quarterly FAERS ASCII archives are obtained from the [FDA quarterly data extracts](https://fis.fda.gov/extensions/FPD-QDE-FAERs/FPD-QDE-FAERs.html) and placed in `upload/` at the repository root. See [reproduction notes](../../docs/reproduction.md) for the expected inputs.
