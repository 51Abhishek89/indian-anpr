# Licence options for a public demo with published weights

Status: **accepted with changes on 2026-12-26**. The final roles are in `DATA.md`;
the text below is the analysis as it stood before the decision.
This is not legal advice. A licence is only as good as the uploader's right to
grant it.

Numbers come from `results/candidate_audit.json`, `results/dataset_audit.json` and
`results/open_images_plates.json`, except where marked "stated" (the publisher's
own claim, not checked by code). "Provenance" and "quality" are judgements from
the file metadata and from looking at a random sample of about 12 images per set.

## Comparison

| Dataset | Stated licence | Images | Boxes | Plate text | Provenance | Quality | Use for released weights |
|---|---|---|---|---|---|---|---|
| Open Images V7, class "Vehicle registration plate" | images CC BY 2.0, boxes CC BY 4.0 | 8157 | 11682 | no | Flickr uploads. Google says it does not verify image licences. | Mostly not Indian (not sampled) | Yes, detection pretraining, with attribution |
| Zenodo 13954136 (Bapatla), `y` series only | CC BY 4.0 | 857 | no | 832 usable | Plausibly the authors' own: 830 Andhra Pradesh plates, 209 with camera EXIF, 1 matches saisirishan | Mostly two-wheelers, parked, daytime | Yes, this subset only. Boxes must be drawn. |
| Zenodo 13954136, the other two series | CC BY 4.0 | 843 | no | yes | **Not the authors'.** 596 of 597 state-named files duplicate saisirishan; the `C` series is foreign web photos | n/a | No |
| tkm22092/indian-number-plate-images | CC0 1.0 | 410 (115 with boxes) | 233 | no | Own phone: 287 with camera EXIF | Kerala streets, small plates, partly labelled | Yes |
| paneraghanshyam/gujarat-vehicle-number-plates | Apache 2.0 | 355 | 359 | no | Own, one university campus | Clean boxes, one state, easy conditions | Yes |
| deepakat002/indian-vehicle-number-plate-yolo | CC0 1.0 | 160 | 261 | no | Own video, one highway camera | Very similar frames, tiny plates | Yes |
| witvixsystem/indian-truck-license-plates-sample | CC BY-NC 4.0 | 470 | 589 | 589 | Own staff photos, faces blurred | High: day and night, two-line plates. Trucks only. Text partly machine-labelled (stated 58% human-checked) | Only if non-commercial weights are acceptable |
| dataclusterlabs/indian-number-plates-dataset | **Conflict:** CC0 on Kaggle, CC BY-NC-ND 4.0 on Hugging Face | 47 | 52 | 25 | Own crowdsourced photos (44 with camera EXIF) | High resolution, varied | No, until the company confirms |
| saisirishan (current) | CC BY-NC-ND 4.0 | 1698 | 1696 | 1583 in Indian format | Web scrape plus own video | See `DATA.md` | No |
| Mendeley sxrnr7hwtk (IURS) | CC BY 4.0 | 19309 (stated, includes augmented copies) | stated | no | **Web scraped** (stated) | Not downloaded | No |
| Indian_LPR (arXiv 2111.06054) | none for the data; CC BY covers the paper only | 16192 (stated) | stated | stated | Authors say they cannot release it | n/a | Not available |
| udayzee05/vehicle-number-plate | CC0 1.0 | 9000+ (stated) | stated | no | File names are Open Images ids, so CC0 is wrong | Not downloaded | No, use Open Images directly |
| kedarsai | CC0 1.0 | 2083 | 2168 | no | Google Images | Heavy duplication | No |

Two CC0 copies of datasets above also exist on Kaggle under licences their
uploaders had no clear right to change (for example an IURS copy marked CC0).
Do not pick a dataset by its licence tag alone.

## Recommendation

**Switch.** Train everything that will be published on permissive data, and keep
saisirishan only as a local evaluation benchmark.

| Role | Data |
|---|---|
| Detector pretraining | Open Images plate class |
| Detector fine-tuning, validation, test | tkm, gujarat, deepakat (853 Indian boxes), plus boxes drawn on the Bapatla `y` series |
| Recognition training | Own synthetic plate generator, plus Bapatla `y` crops |
| External benchmark, never trained on | saisirishan val and test; your own photos |
| Optional extra benchmark | witvix (night and truck plates) |

Why not "keep saisirishan for local experiments and train the released model on
other data": that means tuning on one dataset and shipping a model trained on
another, so the reported comparisons would not describe the deployed model.

Costs of switching:

- Only about 850 Indian boxes exist before annotation, from three narrow sources.
- About 830 Bapatla images need boxes drawn. A detector can propose them and you
  correct them; this needs a box editing tool that does not exist yet.
- Real text labels are almost all Andhra Pradesh two-wheelers, so recognition will
  depend on the synthetic generator. The synthetic-versus-real study in Phase 3
  becomes more important, and its "real only" arm will be weak.
- New index and leakage-safe splits are needed before Phase 1.

Attribution needed on release: Open Images (per image), the Bapatla authors, and
the dataset pages above as a courtesy for CC0 and Apache 2.0.

Residual risk: Open Images licences are unverified by Google, and the Bapatla
record mixed in other people's images, so its authors' care with rights is low.
The `y` series selection rests on the evidence in the table, not on any statement
from them.
