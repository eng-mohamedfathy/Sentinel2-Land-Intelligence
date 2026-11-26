# Changelog

## V2

- Preserved all three original EuroSAT training paths, the historical one-stage EfficientNet variant as an option, and the original RGB and 13-band checkpoint filenames and inference fields.
- Kept the original data split and preprocessing methodology, with explicit paired RGB/TIFF keys, independent generators, quality checks, and per-band NoData handling.
- Added checkpoint loading, automatic recreation of missing EuroSAT weights, epoch-boundary resume, versioned Drive output, strict state reload, and SHA-256 sidecars.
- Integrated the Egyptian archive and four-class filtering, approved scene assignment, optional reconstruction, spatial distance audits, and exploratory dataset and label quality analysis.
- Added matched Egyptian ImageNet and EuroSAT initialization experiments, weighted loss and optional weighted sampling, minority-class evaluation, scene bootstrap and Grad-CAM.
- Exported an independent inference module plus a checkpoint manifest and retained an optional RGB Gradio preview. Existing website integration is prepared through the original contract. The website itself was outside this notebook task.
- Recorded prior metrics as historical values and left all notebook code outputs clear for the new Colab run.
