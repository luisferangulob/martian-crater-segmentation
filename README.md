# Martian Crater Segmentation

**Geospatial computer vision and quantitative evaluation of impact crater measurements**

Reliable crater measurements depend on more than segmentation performance. Image scale, inference-window placement, geographic alignment and reference coverage can affect which craters are detected and how their footprints are measured.

This research software supports the analysis of Mars Context Camera imagery through native raster processing, catalog-referenced mask evaluation, diameter estimation and controlled prediction-stability experiments.

Research by Luis Angulo at the Lunar and Planetary Laboratory, University of Arizona, under the scientific supervision of Roberto Aguilar.

[Planetary science research portfolio](https&#58;//luisferangulob.github.io/mars.html) · [Method contracts](docs/METHOD_CONTRACTS.md) · [Attribution](docs/ATTRIBUTION_AND_RELEASE.md)

## From orbital imagery to measurements

| Stage | Scientific operation |
| --- | --- |
| Raster preparation | Native georeferenced windows, source affine transforms and valid-data masks |
| Footprint construction | Catalog polygon rasterization and explicit pixel-coordinate conventions |
| Instance segmentation | Historical YOLOv8 training and inference implementations |
| Mask evaluation | Catalog matching, IoU and operating-point analysis |
| Diameter measurement | Approximate footprint-based diameter and paired measurement differences |
| Stability analysis | One-to-one window-shift comparison in geographic coordinates |
| Geographic export | Polygon edges and projected-area attributes in the declared Mars CRS |

Mask IoU measures shared area relative to the combined area

$$\operatorname{IoU}(P,R)=\frac{|P\cap R|}{|P\cup R|}$$

Window-relative overlap and geographic overlap answer different questions. The same apparent prediction in a shifted crop may not occupy the same geographic position. Keeping these coordinate systems separate is essential to the failure analysis.

[View actual CTX imagery, saved masks and model comparisons](https&#58;//luisferangulob.github.io/mars.html)

## Experimental design

### October model development

The historical workflow includes adaptive and native-scale crops, geographic ownership logic, mask-aware loss, overlapping-window inference and catalog-referenced evaluation. The inherited manual model is retained for descriptive comparisons. It does not have equivalent shared-validation results.

The model configurations and historical methods are documented in [October reference code](reference/october) and [experiment configurations](configs).

### November glacier investigation

The November references retain separate on-glacier, preliminary impact-associated terrain and STANDARD glacier workflows. Western catalog validation and eastern candidate search use distinct sampling policies. The eastern glacier has no eligible evaluation catalog, so geographic prediction stability is not an accuracy estimate.

See the [November reference code](reference/november).

## Statistical analysis

The portable implementation supports precision and recall from saved prediction scores and reference overlaps, size-binned recall with explicit denominators, paired diameter differences and empirical overlap distributions.

Full precision-recall reconstruction requires the retained prediction scores and prediction-by-reference IoUs, together with the archive score floor. Aggregate AP values or a single operating point are insufficient. Use separate inputs for each model and evaluation protocol.

An unmatched prediction may represent an annotation omission, inadequate overlap or a mistaken detection. It cannot automatically be labeled a false positive.

## Installation

The portable package requires Python 3.10 or later. The exact tested dependency versions are provided in [requirements-tested.txt](requirements-tested.txt). Historical GPU training environments are documented separately.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[figures]"
```

## Reproduce the synthetic analysis

```bash
python scripts/analyze.py fixtures/synthetic_statistics.json demo-output --figures
python scripts/validate_analysis.py demo-output fixtures/synthetic_statistics.json
```

Use a fresh output directory. The demonstration produces CSV and JSON summaries, PNG and SVG figures and a SHA-256 receipt. Its fixtures contain constructed geometry and invented scores for software verification. They do not represent Martian observations or trained-model performance.

## Native imagery example

The following example reads a native window from an authorized CTX mosaic while preserving the source pixels and affine transform.

```python
import rasterio
from martian_craters.ctx import native_crop

source = rasterio.open("permitted-ctx-source.tif")
pixels, valid, grid = native_crop(
    source, col=0, row=0, width=640, height=640
)
source.close()
```

Use `grid.affine()` to retain the cropped geographic reference. Pixel centers and edges are handled explicitly. The GeoPackage export writes polygon edges in the declared Mars coordinate reference system.

## Source organization

| Component | Responsibility |
| --- | --- |
| `martian_craters/ctx.py` | Native georeferenced raster crops |
| `martian_craters/geometry.py` | Footprint geometry and grid operations |
| `martian_craters/evaluation.py` | Catalog agreement and prediction evaluation |
| `martian_craters/analysis.py` | Statistical analysis and figure preparation |
| `martian_craters/export.py` | Geographic vector export |
| `reference/` | Separate historical October and November implementations |
| `configs/` | Historical experiment specifications |
| `scripts/` | Reproducible synthetic analysis and verification |
| `fixtures/` and `tests/` | Constructed data and automated checks |

## Verification and limitations

The release preparation report records **15 passing tests** covering native crop behavior, affine coordinates, mask evaluation, tied-score precision-recall calculations, one-to-one shift matching and the synthetic analysis workflow. Synthetic PNG and SVG generation was also checked.

```bash
python -m unittest discover -s tests -v
```

Historical GPU training and real-scene inference were outside release testing. Production imagery, exact study coordinates, unpublished annotations, model weights and empirical prediction tables are not bundled. The research does not establish crater chronology, surface ages or eastern glacier detection accuracy.

## Research and attribution

**Luis Angulo**  
Lunar and Planetary Laboratory, University of Arizona  
Research supervision by Roberto Aguilar

CTX imagery credit goes to NASA/JPL/MSSS/The Murray Lab. See the [CTX mosaic paper](https&#58;//doi.org/10.1029/2024EA003555) and [source imagery terms](https&#58;//murray-lab.caltech.edu/CTX/).

Preserve collaborators' implementation credits and upstream source notices. Review the applicable [Ultralytics licensing terms](https&#58;//www.ultralytics.com/license), [release report](LPL_RELEASE_REPORT.md) and [attribution documentation](docs/ATTRIBUTION_AND_RELEASE.md) before redistribution. No new project license has been assigned.
