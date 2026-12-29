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

## 6. Classical localisation: propose, then verify

**Concept.** Cheap image operations propose many rectangles (edges, adaptive
threshold, morphology, contours, size and shape filters). A classifier then
rejects the ones that are not plates.

**Why this choice.** It needs no GPU and gives the baseline that the deep detector
has to beat. The localiser sets a ceiling on recall: a plate with no candidate
can never be found, so candidate recall is measured first.

**Intuition.** A plate is a small area with many strong, mostly vertical edges
(character strokes) on a flat background. A Sobel x-gradient followed by closing
with a wide kernel merges the strokes into one blob.

**Pitfall.** Reporting the localiser's recall as detector recall. With hundreds of
candidates per image, recall is high and precision is near zero.

**Interview question.** Your pipeline misses a plate. How do you tell whether the
proposal stage or the classifier is at fault?

## 7. IoU, NMS and detection metrics

**IoU.** area(A and B) / area(A or B). A detection is correct if IoU with an
unmatched truth box is at least 0.5.

**NMS.** Sort boxes by score, keep the best, drop all boxes whose IoU with it
exceeds a threshold, repeat.

**Metrics.** precision = TP / (TP + FP). recall = TP / (TP + FN). FPPI = FP /
images. Detection rate here = share of images with at least one plate found.

**Pitfall.** Matching several detections to one truth box and counting each as a
TP. Also reading precision on a dataset that labels only one plate per image: a
correct detection of a second plate counts as a false positive.

**Interview question.** Two boxes of different sizes are both shifted 10 pixels
from the truth. Which has the lower IoU, and why does that matter for plates?

## 8. HOG and SVM

**HOG.** Split a fixed window into small cells, histogram the gradient directions
in each, weighted by magnitude, then normalise over overlapping blocks. It records
shape and stroke layout and ignores most brightness changes.

**SVM.** Finds the boundary with the largest margin. It minimises
0.5 ||w||^2 + C * sum(max(0, 1 - y_i f(x_i))). Small C allows more training errors
for a wider margin. The RBF kernel exp(-gamma ||x - z||^2) gives a curved
boundary.

**Pitfall.** Cost of an RBF SVM grows with the number of support vectors, both in
model size and in time per candidate. Scale features using training folds only,
which a scikit-learn Pipeline does.

**Speed.** ||x - s||^2 = ||x||^2 + ||s||^2 - 2 x.s, so the kernel values for all
candidates and all support vectors come from one matrix multiplication. Same
decision function, much faster than one vector at a time.

**Interview question.** Why can a linear SVM on HOG be turned into one dot product
per window, while an RBF SVM cannot?

## 9. Hard negatives, group cross-validation and domain shift

**Hard negatives.** Negatives taken from the localiser's own wrong candidates
(grilles, lamps, signs), not random patches, because those are what the verifier
will see.

**GroupKFold.** All samples from one group stay in one fold. Otherwise a plate and
its jittered copy can be on both sides and the score is too high.

**Domain shift.** Cross-validation measures performance on data like the training
data. The score on images from another source is usually lower, so thresholds are
tuned on val from the target source, not on the CV folds.

**Pitfall.** Mining negatives with different candidate settings from those used at
inference. Here negatives were mined with the bilateral filter on, while the
setting chosen on val has it off. This is a known mismatch in the baseline.

**Interview question.** CV average precision is 0.99 and val F1 is much lower. Name
three reasons.

## 10. Bootstrap confidence intervals over groups

**Concept.** Resample the data with replacement many times, recompute the metric,
and take the 2.5 and 97.5 percentiles.

**Why groups.** Frames of one video are correlated, so they carry less information
than the same number of unrelated photos. Resampling single images gives intervals
that are too narrow. Here whole groups are resampled.

**Pitfall.** Concluding two models differ, or do not, only from whether their
intervals overlap. To compare models on the same test set, bootstrap the paired
difference.

**Interview question.** You have 115 images from 9 videos. How much do you trust
the interval?

## 11. Error analysis by slice

**Concept.** One average hides where a model fails. Split the errors by plate
size, shape and pipeline stage.

**Intuition.** Comparing the same slice across datasets separates causes: if
narrow boxes do badly on every set, shape matters on its own.

**Pitfall.** Treating an association as a cause, and tuning on a test set after
looking at its failures.

**Interview question.** Recall drops from 0.76 to 0.12 on a new camera. How do
you find out why?

## 12. Average precision

**Concept.** Rank all detections by score. After each one, compute precision and
recall. AP is the area under that curve, here the mean of the best precision at
101 recall levels. mAP50-95 averages AP over IoU thresholds 0.50 to 0.95.

**Why both.** AP50 asks "was the plate found". AP50-95 also rewards tight boxes,
which matters for the OCR crop.

**Pitfall.** AP needs low-confidence detections. Computing it after applying the
operating threshold cuts the curve short and lowers the score.

**Interview question.** Two detectors have equal AP50 but different AP50-95. What
differs?

## 13. Measuring latency

**Method.** Fixed images, fixed thread count, warm-up, several passes, report p50
and p95, and include preprocessing and NMS.

**Pitfall.** Timing with little free memory (swapping), or timing only the
network and not the rest of the pipeline.

**Interview question.** p50 is 80 ms and p95 is 400 ms. What would you check?

## 14. Resuming training

**Concept.** Weights alone are not enough. Optimiser state, epoch, the average of
weights, the best score and the early stopping counter must be restored, or the
learning rate schedule and stopping behave differently.

**Pitfall.** Saving only to the VM disk, which is lost on disconnect.

**Interview question.** What changes if you restart from the weights only?

## 15. Ablations split across machines

- **Concept:** an ablation changes one thing and keeps everything else fixed.
- **Why it matters here:** the grid ran on Colab and the ablation on Kaggle, where
  torch and augmentation libraries may differ. So n640 is rerun on Kaggle as a
  control, and the variants are compared with it, not with the Colab run.
- **Intuition:** measured difference = effect of the change + seed noise +
  environment difference. One run per setting cannot separate them.
- **Pitfall:** reading a gain of about 0.01 mAP50-95 as a real effect. A control
  removes the environment term but not the noise; several seeds would be needed.
- **Interview question:** your variant beats the baseline by 0.012 mAP. How do you
  know it is not noise?

## 16. CRNN and CTC loss

- **Concept:** convolutions turn a 32x192 image into 48 column features, a BiLSTM
  reads them, and each column outputs one of 36 characters or a blank.
- **Why:** no character boxes are needed, only the plate string.
- **Formula:** p(y|x) = sum over all column paths that collapse to y (merge repeats,
  drop blanks) of the product of per-column probabilities. The loss is -log p(y|x),
  computed with a forward recursion over (column, position in y with blanks).
- **Pitfall:** "11" needs a blank between the two ones, and the number of columns
  must be at least the length of the string.
- **Interview question:** why does CTC need a blank symbol?

## 17. Synthetic training data

- **Concept:** render plates with known text, then degrade them like camera crops.
- **Why:** real labelled Indian plates are few and licence restricted.
- **Intuition:** the model learns what varies in training. Whatever the generator
  does not vary (real fonts, dirt, glare) is where it will fail: the domain gap.
- **Pitfall:** a high score on synthetic validation says little about real plates.
  Also, generated strings must not include evaluation plates.
- **Interview question:** how do you tell whether synthetic data or real data is
  what your model is missing?

## 18. CER and exact match

- **Concept:** CER = (substitutions + deletions + insertions) / reference length,
  from the edit distance. Exact match is the share of plates read with no error.
- **Why both:** one wrong character is a wrong vehicle, but CER shows progress that
  exact match hides.
- **Intuition:** with independent errors, exact match is about (1 - CER)^10 for a
  10 character plate, so 2% CER is about 82% exact.
- **Pitfall:** tuning format correction on test. It encodes knowledge about plates
  and must be chosen on val like any other setting.
- **Interview question:** can CER exceed 1?

## 19. Check an exported model against the original

- **Concept:** an export (PyTorch to ONNX) plus your own pre and post-processing is a
  new program. Compare its outputs with the framework's on real images.
- **What happened here:** the first decoder expected final boxes but the export gave
  raw candidates, and forcing the end-to-end head changed the scores. Comparing boxes
  and scores with Ultralytics caught both.
- **Intuition:** same input, same weights, same output. Any gap is a bug in letterbox,
  channel order, scaling or decoding.
- **Pitfall:** judging by eye. A shifted letterbox or a different head still draws
  plausible boxes.
- **Interview question:** your ONNX model is less accurate than the PyTorch one. How
  do you find out why?

## 20. Letterbox rounding

- **Concept:** letterboxing resizes to whole pixels, then pads. To map a box back,
  divide by the factor actually applied on each axis, new size / old size, not by the
  nominal min(640/h, 640/w).
- **Formula:** x = (x_model - pad_x) / (new_w / w), and the same for y.
- **What happened here:** the ONNX check matched 442 of 468 boxes at IoU 0.99, with
  equal scores. The rest differed by under 0.3 px vertically. After the fix all 468
  matched (`results/detector/onnx_check.json`).
- **Pitfall:** equal scores show the model and its input are right; the gap is then
  in post-processing. On small plates a fraction of a pixel moves IoU visibly.
- **Interview question:** why can a 1 px error matter more for AP50-95 than for AP50?
