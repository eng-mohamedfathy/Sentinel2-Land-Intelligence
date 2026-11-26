# Experiment plan

## EuroSAT reproduction

Use the original 18,900/4,050/4,050 stratified split with seed 42. Match the RGB and TIFF views on class and filename stem, preserve their split membership, and report paired test scores. Input resolution defaults to 224 × 224. RGB preprocessing uses ImageNet normalization and train-only flips and small rotations. Multispectral normalization uses valid pixels from the training split only, with training flips and right-angle rotations.

| ID | Model and input | Initialization | Optimizer and learning rate | Epochs / patience | Best checkpoint criterion |
|---|---|---|---|---|---|
| U1 | ResNet50 RGB | ImageNet | Adam, 1e-4 | 15 / 4 | Validation loss |
| U2 | EfficientNet-B0 RGB, last two feature stages | ImageNet | Adam, 1e-4 | 15 / 6 | Validation loss |
| U3 | ResNet50, 13 bands | Expanded ImageNet stem | AdamW, 3e-4 | 20 / 5 | Validation loss |
| U2_LEGACY | EfficientNet-B0 RGB, final feature stage | ImageNet | Adam, 1e-4 | 15 / 4 | Validation loss |

U3 fine-tunes the input stem, final residual stage and classifier. It uses ReduceLROnPlateau with factor 0.5, patience 2, minimum learning rate 1e-6 and AdamW weight decay 1e-4. RGB uses the original constant rate. The two RGB experiments seed their DataLoaders independently instead of inheriting the shuffled generator state of a previously executed model. Benchmark comparisons use the same held-out patch keys.

## Egyptian experiments

| ID | Architecture | Initialization | Imbalance treatment |
|---|---|---|---|
| E0 | Majority prediction | Egyptian training frequencies | None |
| E1 | ResNet50 | ImageNet | Standard cross-entropy |
| E2 | ResNet50 | U1 EuroSAT RGB | Standard cross-entropy |
| E3 | EfficientNet-B0 | ImageNet | Standard cross-entropy |
| E4 | EfficientNet-B0 | U2 EuroSAT RGB | Standard cross-entropy |
| E5_INET | ResNet50 | ImageNet | Weighted cross-entropy |
| E5_EURO | ResNet50 | U1 EuroSAT RGB | Weighted cross-entropy |
| E5_SAMPLE_INET | ResNet50 | ImageNet | Weighted sampling, optional |
| E5_SAMPLE_EURO | ResNet50 | U1 EuroSAT RGB | Weighted sampling, optional |

Use the approved 5,503/1,169/1,145 patch split, with 16/3/4 scenes. Train the final stages and head, with fixed early blocks. Default Egyptian runs use AdamW at 1e-4, weight decay 1e-4, at most 15 epochs and patience 5. ReduceLROnPlateau follows unweighted validation loss. Validation macro F1 selects the checkpoint, with validation loss breaking ties. Egyptian mixed precision is enabled when CUDA is available. Use identical settings and the same four-class head initialization for controlled pairs.

Compare E1/E2, E3/E4 and E5_INET/E5_EURO for initialization effects, and E1/E5_INET or E2/E5_EURO for weighted loss. Each optional sampling arm is compared with its corresponding standard arm. Select hyperparameters on validation performance. Report accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, per-class support, minority recall, training time, batch-1 forward latency, and checkpoint sizes. Egyptian scene bootstrap intervals are exploratory with four test scenes. Any test conclusions are restricted to the supplied scene partition and automatic reference labels.
