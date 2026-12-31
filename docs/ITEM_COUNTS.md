# Why 1,076 items contain 601 strings

The generator produced four outputs for each of 660 selected cases. In [write_adjudication](../source/primary/src/ragv3/generate.py), each case starts with an empty dictionary. The function strips leading and trailing whitespace and groups equal responses within that case. Each group gets one item ID. Identical text in another case gets another ID.

| Quantity | Count |
|---|---:|
| Arm assignments in the study summary | 2,640 |
| Distinct worksheet IDs, G00000 through G01075 | 1,076 |
| Distinct question texts | 437 |
| Distinct question and answer text pairs | 778 |
| Distinct answer strings across all cases | 601 |
| Strings appearing once | 448 |
| Strings appearing more than once | 153 |

For example, if two arms both return `UNKNOWN` in one case, they share an item. The same answer in a second case creates another item. This string occurs in 269 items and accounts for 268 of the 475 occurrences beyond the first occurrence of each string. The remaining 207 come from other repeated strings.

**Class exercise.** In [the frequency histogram](../results/ITEM_COUNTS.json), each key is a frequency and each value is the number of strings with that frequency. Sum the values to obtain 601. Multiply each frequency by its value and sum to obtain 1,076.

The worksheet was reconstructed from the five identifying and response fields of the provisional sheet with the original four empty scoring fields. Its SHA-256 matched the archived blind-input digest. The private case key was unavailable for an independent assignment replay. The counts describe worksheet structure and do not establish statistical independence. Global deduplication would change the weighting and discard context. All reported effects retain the study's original units.
