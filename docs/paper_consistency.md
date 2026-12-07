# Paper to code consistency

This page records how the public release maps onto the manuscript description
of DELOS and flags the places where the release differs in representation from
the text.  The code is authoritative for the released architecture.

| Manuscript statement | Implementation | Status |
| --- | --- | --- |
| Encoder: five convolutional blocks, two Conv1d(kernel 5, padding 2) per block, channels 1 -> 16 -> 32 -> 64 -> 128 -> 256, MaxPool1d, batch normalization, dropout 0.3 (Sect. 2.2.3) | exactly this structure in DELOSEncoder | match |
| Encoder output: 2048-dimensional feature vector (Sect. 2.2.3) | feature_dim = 2048 | match |
| "Global average pooling then averages each channel over phase to produce the 2048-dimensional feature vector" (Sect. 2.2.3 and the implementation appendix) | the code flattens the final 256 x 125 feature map and applies AdaptiveAvgPool1d(2048) | **implementation note**: the release follows the reference network rather than the simplified wording of the text; the two are not mathematically identical |
| Projection network: two fully connected layers, z = W2 ReLU(W1 h) (projection equation) | 2048 -> 2048 -> 128, L2-normalized output | match; D_p = 128 is the implementation value |
| Classifier: three fully connected layers, softmax over two classes, cross-entropy (the implementation appendix) | 2048 -> 512 -> 512 -> 1 with batch normalization and dropout, sigmoid output and binary cross-entropy | **equivalent parameterization**: the softmax transit-class probability equals the sigmoid output; the release uses the single-logit form |
| Supervised contrastive loss with temperature 0.07 (Sect. 2.2.5) | SupConLoss(temperature=0.07, base_temperature=0.07) | match; the code averages the loss over anchors, the paper writes the summed form (constant factor) |
| 100 views per pair (Sect. 2.2.2) | n_views = 100 in the dataclass, config and loader | match; the augmentation that creates the views is not part of this release |
| 32 pairs per training batch (Sect. 2.2.2) | batch_size = 32 counts pairs | match; the paper's inference batch of 128 light curves is not part of this release |
| Input: 4096 phase bins, per-curve z-score normalization (Sects. 2.1.3 and 2.1.4) | the dataset expects 4096 float32 values per view already normalized to zero mean and unit standard deviation; the loader does not renormalize | match (contract); users must apply the normalization when preparing pairs |
| 14 training epochs (the implementation appendix) | epochs = 14 | match |
| Kaiming initialization (Sect. 2.3.2) | PyTorch default Kaiming-uniform initialization for convolution and linear layers | consistent |
| Learning-rate warm-up and early stopping (Sect. 2.3.2) | linear warm-up over two epochs and early-stopping patience of five epochs | implemented; the lengths are release defaults because the paper does not state them |
| Optimizer not stated in the paper | Adam with betas (0.9, 0.999), eps 1e-8, no weight decay | release default |
| Source-level split of training/validation/test sets (Sect. 2.3.2) | documented as a requirement (keep all views of one source in one split) and checked only through the directory layout | not enforced by the code |
| Simulator, detrending and search/inference pipeline | not included in this release | intentionally out of scope |

## Consequences for reproduction

The release contains no trained weights, and the simulator, detrending and
search modules are not public.  The paper's numerical results therefore cannot
be reproduced from this repository alone; the code is intended for reuse,
retraining and extension with user-provided pairs in the documented format.
