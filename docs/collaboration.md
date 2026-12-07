# Scope of the release and collaboration

DELOS was developed as a complete framework: a simulator for physically
motivated training pairs, a detrending and preprocessing pipeline, the
contrastive network and its training loop, and a blind-search implementation
that builds and searches the score periodogram.

This repository releases the **network and training** parts only.  The
simulator, detrending and search/inference code are part of the team's
scientific core and are not public.  Trained weights are not included either.

We are very happy to collaborate with individuals or teams who would like to

* improve or extend the underlying DELOS contrastive framework (encoder,
  projection, loss, augmentation strategy, training procedure);
* use the network for other signal populations, for example longer orbital
  periods, eclipsing or pulsating signals, or other periodic searches;
* apply DELOS to other faint-signal detection problems, in time-domain
  astronomy or beyond.

For collaborative projects we can share the simulator, detrending and search
code where appropriate.  If you are interested, please open an issue in this
repository or contact the corresponding author of the DELOS paper, Jian Ge
(jge@shao.ac.cn), or the first author, Qingtian Liu
(qtxplorer@shao.ac.cn).  We are glad to discuss data formats, training
configurations and potential joint work.
