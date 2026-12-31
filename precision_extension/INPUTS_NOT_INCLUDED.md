# Cached input matrices

`results/inputs/` (six Float32 `.npy` files, about 250 MB) is not stored in this Git repository because of its size. The expected input hashes are in `results/verification.json`. The repository checksum manifest covers included files only. To rerun the precision study, place the six files from the archived data deposit in `results/inputs/` and follow `REPRODUCE.md`. The BGE-M3 corpus matrix has the same SHA-256 as the one in `mechanism/INPUT_HASHES.json`.
