# Figure text inventory
All labels below are extracted from the same calls that write the SVG text. Repeated labels are listed once.

## figure_1_architecture

- Cell segmentation pipeline
- Input image
- standard
- Input adaptation
- Appearance-conditioned normalization
- prior
- Stain-conditioned modulation
- Hiera encoder + U-shaped decoder
- Group feedback
- ours
- Semantic / boundary heads
- Fixed-parameter watershed → instances
- Identity-preserving evaluation
- Source-grouped statistics
- Single entry; no stain split
- Float conversion; 1 → 3 channels
- Preserve 16-bit precision
- Image statistics → scale and shift
- No stain labels
- Classifier → embedding
- → decoder modulation
- Full fine-tuning
- 2×2 windows → 15 partitions
- Within-group feature averaging
- Re-prediction
- Overlapping-window consistency
- standard: standard component
- prior: prior component
- ours: this work

## figure_2_joint_partitions

- (a) Joint partitions
- 0
- 1
- 2
- 3
- K4: all 6 pairs
- 4 edges + 2 diagonals
- B4 = 15 set partitions
- (b) Partition probabilities
- Four cell features
- MLP
- 15 logits
- softmax
- P(π): valid set partitions
- Marginalization
- q_ij
- Globally compatible marginals
- Separate edge thresholding:
- transitivity is not guaranteed
- (c) Window interpretation
- Incorrect: 4 edges only
- Diagonal-only merges are invisible
- 3 such partitions vs. all separate
- Correct: K4
- 15 classes; all 6 pairs
- No additional parameters

## figure_3_feedback_consistency

- (a) Two-pass refinement
- Features F
- Pass 1: 15-class distribution
- Within-group feature averaging
- Updated features
- Pass 2: final prediction
- Pass 1 provides a regrouping plan
- (b) Pairwise inconsistency example
- 1
- 2
- 3
- same
- different
- mean(1,2)
- mean(1,2,3)
- mean(2,3)
- Average: F′_i = (1/|S_i|) Σ_{j∈S_i} F_j
- Shared feature 2 mixes into both endpoints
- Pass 2 reassesses the updated features
- Illustrative pairwise decisions;
- not a valid partition
- Correction is not guaranteed
- (c) Overlapping windows
- Two shared cells
- Horizontally adjacent 2×2 windows
- Ground-truth consistency check
- Scope: 200 images
- Check the relation of the two shared cells
- Prediction disagreement → consistency loss