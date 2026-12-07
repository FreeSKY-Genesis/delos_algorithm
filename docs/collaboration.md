# Scope of the release and collaboration

DELOS was developed as a complete framework: a simulator for physically
motivated training pairs, a detrending and preprocessing pipeline, the
contrastive network and its training loop, and a blind-search implementation
that builds and searches the score periodogram.

This repository releases the **network and training** parts only.  The
simulator, detrending and search/inference code are maintained in the team's
private repository, are part of the scientific core, and are not public.
Trained weights are not included either.

We very much welcome collaboration with individuals or teams from academia,
industry, or any other organization who are interested in algorithm
development and major scientific questions, including, among other topics,

* improving or extending the underlying DELOS contrastive framework (encoder,
  projection, loss, augmentation strategy, training procedure);
* extending the network to other signal populations (e.g., exoplanets with
  longer orbital periods), eclipsing or pulsating signals, or other periodic
  searches;
* applying DELOS to other faint-signal detection problems, in time-domain
  astronomy or beyond.

Upon reasonable request, we are happy to share the simulator, detrending, and
search code to support related research.  If you are interested, please open an
issue in this repository or contact the corresponding author of the DELOS
paper, Jian Ge (jge@shao.ac.cn), or the first author, Qingtian Liu
(qtxplorer@shao.ac.cn).  We are glad to discuss data formats, training
configurations and potential joint work.
