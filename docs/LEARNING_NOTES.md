# Learning notes

## 1. Data leakage and group splits

**Concept.** A test score estimates performance on data the model has not seen.
If frames of one car are in both train and test, the model can score well by
remembering that car, and the estimate is too high.

**Why this choice.** Images are linked by video, plate text, content and visual
similarity, and whole linked groups are assigned to a split.

**Intuition.** "Related" is transitive: if A shares a video with B, and B shares
a plate with C, then A, B and C must stay together. That is finding connected
components, done here with union-find (near O(1) per merge).

**Pitfall.** A random per-image split of video frames. Also removing duplicates
before grouping, which throws away links the duplicate carried.

**Interview question.** Your validation mAP is 0.98 but the model fails on a new
camera. What would you check first?

## 2. Perceptual hashing

**Concept.** MD5 changes completely if one byte changes. A perceptual hash changes
only a little when an image is resized or recompressed.

**Method.** Resize to 32x32 grayscale, take the 2D DCT, keep the 8x8 lowest
frequencies, set bit k to 1 if coefficient k is above the median. Similarity is
the Hamming distance, popcount(a XOR b).

**Why DCT.** Low frequencies describe layout. High frequencies describe noise and
compression artefacts, which we want to ignore.

**Why the median.** It makes about half the bits 1, and a brightness shift only
moves the first (DC) coefficient.

**Pitfall.** Picking the threshold without looking at pairs. It also misses
crops and large viewpoint changes, so it cannot be the only grouping rule.

**Interview question.** How would you find near-duplicates among 10 million
images, where comparing all pairs is impossible? (Multi-index hashing, BK-trees,
or embeddings with approximate nearest neighbour search.)

## 3. Label noise

**Concept.** Ground truth is made by people and contains mistakes.

**Why it matters.** If a share p of test labels is wrong, a perfect model would be
marked wrong on those, so measured exact-match accuracy is capped near 1 - p.
Differences between two models that are smaller than the noise mean little.

**Practice.** Audit a random sample, not the odd-looking cases only. Format rules
catch `TERRANO` but not a valid-looking wrong digit.

**Sampling error.** For an observed share p in n samples, the standard error is
sqrt(p(1-p)/n). With n = 200 and small p this is a few percentage points at most,
so the audit gives a rough rate only.

**Pitfall.** Fixing test labels only where your model disagrees with them. That
biases the score upward.

**Interview question.** Your model disagrees with 3% of labels. How do you decide
whether the model or the label is wrong?

## 4. Dataset licences and EXIF

**Licences.** NC forbids commercial use. ND forbids distributing adapted copies,
which covers cropped or annotated images in a repo.

**EXIF.** Phone photos store rotation as metadata. Different libraries apply it
differently, so labels and pixels can disagree. Here all image loading goes
through one function, `load_rgb`.

**Pitfall.** Mixing `cv2.imread` (applies EXIF orientation by default) and
`PIL.Image.open` (does not).

**Interview question.** Boxes look right in the labelling tool and rotated 90
degrees in your training loader. Why?

## 5. Data provenance

**Concept.** A licence tag is a claim by the uploader. It only holds if the
uploader owned the images.

**Checks used here.** Camera EXIF, consistency of place and style, file naming
schemes, and perceptual-hash overlap with older public datasets.

**What it caught.** A CC BY 4.0 record in which one file series duplicated an
older NC-ND dataset and another was foreign web photos.

**Pitfall.** Combining datasets without de-duplicating across them. The same photo
can then be in training (from one dataset) and test (from another), which is
leakage even though each dataset looks clean alone.

**Interview question.** You merge five public datasets and accuracy jumps. What
do you check before believing it?
