# Verification report

## Source materials

Reviewed the supplied EuroSAT notebook (Land_Type_Classification_Final(2).ipynb),
the Egyptian analysis notebook (Untitled3(1).ipynb), the Egyptian ZIP, and the
approved CSV. The EuroSAT notebook explicitly identifies its saved metrics as
historical because its later revisions had not been rerun. V2 preserves those
reference figures in Markdown and leaves code cell outputs clear.

## Data checks

- The official RGB archive loaded 27,000 JPEG patches in the expected ten-class
  order. The stratified split contains 18,900 / 4,050 / 4,050 patches. The decoded
  RGB audit found zero exact duplicate images.
- The official multispectral ZIP matched the recorded MD5 and paired one-to-one
  with all 27,000 RGB class and filename-stem keys. All TIFFs were decoded and
  checked for channel count, shape, validity, and exact cross-split duplicates.
  Training-only band means and standard deviations agreed with the historical
  values at the precision printed in the source notebook.
- The Egyptian ZIP has 8,319 RGB patches. Applying the source filter gives
  7,817 four-class candidates and 502 exclusions. The approved CSV contains
  exactly these candidates. All decoded PNG pixel digests matched the metadata.
- The approved split uses 23 unique scenes, with no repeated patch IDs, identical
  decoded images, or shared scene IDs across splits. The original assignment
  shared 21 scenes. The 10,000-permutation reconstruction reproduced the approved
  assignment with objective 0.0040255244.

| Class | Train | Validation | Test | Selected |
|---|---:|---:|---:|---:|
| AgriculturalLand | 604 | 176 | 108 | 888 |
| BuiltUp | 287 | 36 | 24 | 347 |
| Desert | 4,176 | 860 | 893 | 5,929 |
| WaterBodies | 436 | 97 | 120 | 653 |
| Total | 5,503 | 1,169 | 1,145 | 7,817 |

| Pair | Original minimum center distance (km) | Approved minimum center distance (km) |
|---|---:|---:|
| Train / validation | 3.6204 | 1.2856 |
| Train / test | 3.6204 | 1.2055 |
| Validation / test | 3.6204 | 1.2800 |

The distances are projected center-to-center measurements. The scene split
removes scene ID overlap and permits closer samples across splits than the
original spatial-block assignment. The archive documents automatic reference
labels and zero human-verified labels. Its Egyptian reflectance sidecars
contain only the three source RGB bands, so a 13-band Egyptian training
experiment is unavailable for this release.

## Execution coverage

- Jupyter format, code-cell syntax, English-only text, and cleared execution
  counters were checked.
- Data verification used the actual supplied Egyptian files and the official
  EuroSAT archives.
- A real-data CPU smoke run trained U1, U2 and U3 on small EuroSAT subsets and ran
  the ImageNet, EuroSAT-transfer, and weighted-loss Egyptian arms on small
  Egyptian subsets. It exercised per-class evaluation, checkpoint saving,
  strict CPU reload, inference preprocessing parity, score export, and
  Grad-CAM. A separate Egyptian smoke run also exercised weighted sampling and
  optional gradient norm logging.
- U1 successfully resumed after a simulated interruption immediately after its
  first committed epoch. Its completed deployment checkpoint loaded on a
  subsequent call. All architecture/input combinations produced the expected
  10- or 4-class outputs in a separate 224 × 224 CPU shape check.
- The smoke runs used reduced data, epochs and CPU execution to verify the
  workflow. Their metrics are excluded from the delivered notebook.
- Full-scale GPU training, full held-out model evaluation and Google Drive
  authorization were not performed here. Final checkpoints, scores, and timings
  will be produced on Colab. The original external checkpoints were unavailable.
- Reproduction retains the source methodology with a separate random generator
  per experiment. Hardware, library versions, and the prior RGB generator state
  can change exact numeric results.
