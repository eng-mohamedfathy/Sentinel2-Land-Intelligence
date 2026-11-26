# Verification report

## Sources and scientific results

Reviewed the executed `Land_Type_Classification_Final_V2(2).ipynb` and
`Land_Type_Classification_Post_Training.ipynb`. The post-training notebook
lists the exported tree, records the SHA-256 and CPU loading checks for all
nine original models, and displays the exported V2 comparison tables.
The application adapts the exact loader and prediction signature written
by the main notebook. Runtime uses the existing on-disk project module.

| Check | Verified source value |
|---|---|
| V2 Egyptian E1 test accuracy | 99.74% on 1,145 patches |
| V2 EuroSAT U1 RGB test accuracy | 98.22% on 4,050 patches |
| V2 EuroSAT U3 multispectral test accuracy | 98.84% on 4,050 corresponding patches |
| Egyptian deployment selection | E1 ranked first by validation Macro F1 (0.993961) |
| Egyptian dataset | 8,319 original, 7,817 selected, 502 excluded, 23 scenes |
| Egyptian scene split | 5,503 / 1,169 / 1,145 patches in 16 / 3 / 4 scenes |
| EuroSAT dataset | 27,000 paired patch IDs, two modalities and ten classes |
| EuroSAT split | 18,900 / 4,050 / 4,050 patches |
| Team and supervisor | Verified from page 1 of the DEPI NHA-5-305 V2 presentation |

The three deployment accuracies agree with the stated expectations. The
post-training notebook's 20-image local check is a selected subset of the
existing Egyptian held-out set. Its 100% score is excluded from the official
test accuracy figures. Historical EuroSAT results have a separate label.
The controlled V2 comparisons show lower Macro F1 for the tested transfer
and weighted-loss variants in their respective pairs, with some class
recall gains.

No patch coordinates are bundled. The location chart activates only if
the local project supplies the approved coordinate metadata. The closest
train-to-test patch centers in the approved Egyptian split were 1.2055 km
apart despite disjoint scene IDs.

## Checks performed

- Python source compilation and imports passed on Linux and Python 3.12.
- Seven automated tests passed, including default navigation, page rendering
  through Streamlit AppTest, RGB and TIFF input validation, automatic routing,
  CSV output, path handling, dataset partition totals, and analytics handling
  of missing or invalid local exports.
- CPU inference against the exact source module extracted from the attached
  notebook passed with isolated architecture-compatible checkpoints for E1, U1
  and U3. Named and unnamed 13-band TIFF branches were exercised, including
  the named-band reordering path. The predicted-class Grad-CAM overlay was
  produced by the model in the isolated service checks. The test checkpoints
  had temporary, untrained weights and were used strictly to verify integration.
- The live Streamlit server started and returned a successful health check.
  Chromium verified all three primary pages, three analytics tabs, chart rendering,
  project sample selection, three automatic routes, CSV downloading, and
  intentional rejection of a 12-band TIFF and an Egyptian multispectral request.
  Named and unnamed TIFFs required a confirmation before analysis. The desktop
  and 390px layouts were visually inspected. The mobile illustration was removed
  from the narrow layout so the analysis action stays in the initial viewport.
- The default Chromium executable was unavailable in the Linux environment.
  Browser verification completed using a separate headless Chromium runtime.
  The browser package and all QA inputs were confined to the test workspace.

## Project resources and remaining checks

The user's actual trained checkpoints, Windows virtual environment, real
`test_samples/` and on-disk `results/` tree were unavailable in the test
workspace. Their structure and historical checks were verified from the
executed notebook. The included integration script verifies integrity, CPU
loading, output and optional Grad-CAM with the local files. The BAT and
PowerShell launchers were reviewed for quoting, relative paths and dependency
handling. They require Windows to execute.

The application uses CPU inference, a one-model cache, and a 20 MB per-file
limit. Users explicitly confirm the origin and raw encoding of 13-band TIFFs.
The bundled notebook evidence preserves displayed numeric precision. Local
matching V2 exports take precedence. Missing per-image exports suppress
unavailable detailed views. The website writes no project resources during
classification or analytics.
