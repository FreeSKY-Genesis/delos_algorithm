# Network

The DELOS network maps one folded light curve of 4096 phase bins to a
transit-likeness score in [0, 1].  It is implemented in `delos/model/delos.py`.

## Encoder

Five one-dimensional convolution blocks:

| Block | Channels | Layers |
| --- | --- | --- |
| 1 | 1 -> 16 | Conv1d(5, padding=2), BatchNorm1d, ReLU, Conv1d(5, padding=2), BatchNorm1d, ReLU, MaxPool1d(5, 2), Dropout(0.3) |
| 2 | 16 -> 32 | same structure |
| 3 | 32 -> 64 | same structure |
| 4 | 64 -> 128 | same structure |
| 5 | 128 -> 256 | same structure |

The flattened feature map is adaptively average-pooled to a 2048-dimensional
vector.  An input tensor has shape `[batch, 1, 4096]` (a flat
`[batch, 4096]` input is also accepted and unsqueezed internally).

## Projection head and classifier

* Projection head (training only): 2048 -> 2048 -> 128, with the output
  L2-normalised.  It produces the embeddings used by the supervised contrastive
  loss.
* Classifier: 2048 -> 512 -> 512 -> 1, with batch normalisation and dropout,
  followed by a sigmoid.  The output is the transit-likeness score.
* `DELOS` wraps encoder + classifier for inference; `DELOSContrastiveModel`
  returns both the projected embeddings and the encoder features during
  training.

## Loss

`delos/model/losses.py` implements the supervised contrastive loss of Khosla
et al. (2020), derived from the SupContrast reference implementation
(MIT licence).  The temperature is 0.07 by default.  The classifier is trained
with binary cross-entropy.

## Implementation notes relative to the manuscript

* The manuscript describes the pooling stage as global average pooling; the
  implementation flattens the final 256 x 125 feature map and applies
  \texttt{AdaptiveAvgPool1d(2048)}.  The code is the reference implementation.
* The classifier is written as a two-class softmax with cross-entropy in the
  manuscript and implemented as the equivalent single-logit sigmoid with binary
  cross-entropy, plus batch normalisation and dropout.
* The supervised contrastive loss is averaged over anchors, while the
  manuscript writes the summed form; the difference is a constant factor.

See [paper_consistency.md](paper_consistency.md) for the full mapping.

## Checkpoints

Checkpoints are versioned bundles (no pickled code):

```python
{
  "format_version": 1,
  "architecture": "delos-v1",
  "encoder": {...state dict...},
  "classifier": {...state dict...},
  "metadata": {...}
}
```

`load_delos(path)` returns `(model, metadata)`; `save_checkpoint(...)`
writes the same format.  `convert_legacy` can convert the original
full-object pickles of the development code if needed.
