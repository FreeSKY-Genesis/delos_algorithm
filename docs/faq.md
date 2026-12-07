# FAQ

**Is the full DELOS pipeline public?**
No.  This repository releases the network and training code.  The simulator,
detrending and search/inference modules remain part of the team's scientific
core.  Upon reasonable request, we are happy to share these components to
support related research; please contact the authors through
[docs/collaboration.md](collaboration.md).

**Are trained weights available?**
No.  The repository contains code only.  You can train on your own FITS pairs;
see [data_format.md](data_format.md) and [training.md](training.md).

**Why is the input 4096 bins?**
The 4096-bin binned representation is the input used by the DELOS network and
is described in the paper (Sect. 2.1.3).  The repository does not perform the
folding or binning; it expects the pairs already in that format.

**What normalization should the views use?**
Each folded curve is normalized to zero mean and unit standard deviation
(z-score), following Sect. 2.1.4 of the paper.  The loader does not renormalize
the input.

**How many views should a pair contain?**
The default is 100, matching the paper.  Keep all views of one source in the
same split (training or validation).

**Why is the batch size 32 pairs rather than 128?**
The training loop counts pairs per batch: 32 pairs, i.e. 32 x 100 views.  The
paper's inference batch of 128 light curves is not part of this release.  See
[paper_consistency.md](paper_consistency.md).

**The paper describes a softmax classifier but the code uses a sigmoid.**
The two are the same two-class model: the softmax transit-class probability
equals the single-logit sigmoid output.  The release uses the single-logit
form with binary cross-entropy.

**Are shell completions and a man page available?**
Yes.  The repository ships bash, zsh and fish completions in
`completions/` and a roff manual page at `man/delos-train.1`.  Install them with
`make install-completions install-man PREFIX=/usr/local` or source the
completion file directly.  The files are checked against the CLI in the test
suite.

**Is there a machine-readable configuration schema?**
Yes: `configs/train.schema.json` validates the YAML training configuration and
is kept in sync with the `TrainConfig` dataclass.

**Can I use the encoder with my own data?**
Yes.  Any folded curve of 4096 normalized values can be passed to the encoder
or the full `DELOS` model; see the Usage section of the README.

**How do I get the simulator, detrending or search code?**
They are not public.  Upon reasonable request, we are happy to share these
components to support related research.  If you are interested in a
collaboration on the framework or on applications to other signal populations,
contact the authors listed in [docs/collaboration.md](collaboration.md).
