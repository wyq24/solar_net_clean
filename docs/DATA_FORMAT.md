# Prepared data contract

The training and imaging paths in this release operate on prepared simulation products. Data are not bundled.

## File correspondence

For each split (`trainingset_fullnumpy`, `validationset_fullnumpy`, `testset_fullnumpy`) and sample stem, supply:

| Relative path under the data root | Product |
| --- | --- |
| `<split>/<sample>_gdth.fits` | Ground-truth image |
| `<split>_dirty/<sample>_dirty.fits` | Dirty image |
| `<split>_PSF/<sample>_PSF.fits` | PSF image with `psf_sum` FITS header value |
| `<split>_mat/<sample>.mat` | Processed uv coordinates and imaging weights |

Images must share the configured image dimensions and physical scaling. The public workshop configuration explicitly sets 512 × 512 pixels and 4.80132 arcsec per pixel. Do not infer the geometry from the preprint's 1024 × 1024 experiment.

After stage N1, the next training stage reads matching products in `<split>_recN1` and `<split>_resN1`. The pattern repeats for later stages. Preserve complete sample identifiers, including date, time slot, and channel where applicable.

## Processed MAT files

The authoritative loader is `read_uv_from_processed_mat` in `src/utils/io_model.py`.

- `uv` contains the two coordinates in the operator's existing axis/sign convention, already expressed in radians per pixel. It is not a raw MeasurementSet uvw array. The current loader removes two leading singleton dimensions; stored shape `(1, 1, 2, N)` produces `(2, N)` and is then batched for the operator as `(B, 2, N)`.
- Prefer an explicit operator half-weight field named `imweight`, `imweight_half`, or `nWimag_half`, in that priority order.
- Otherwise, `nWimag` is interpreted as the **full imaging weight** `W_img`. The loader constructs `imweight = nW * sqrt(W_img)`, treating `nW` as one if absent.
- The operator consumes weights shaped `(B, 1, N)`. The loader normalizes singleton dimensions before batching.
- Preserve the producer's numeric metadata. MAT strings are not a general supported metadata channel in the current tensor conversion path.

Do not feed raw converter output directly into this loader without preparing the processed `uv` and weight fields. `scripts/data_generation/ms2mat/ms2mat.py` is a legacy MeasurementSet converter requiring `python-casacore`; it is not a complete end-to-end FASR dataset builder.

## Operator normalization

With `w_half = nW * sqrt(W_img)`, the operator applies

```text
A(x)  = w_half * F(x)
At(y) = F^H(w_half * y)
residual(x) = dirty - Re[At(A(x))] / PSF_peak
```

`Operator.backproj_data(y)` expects visibilities already half-weighted once. Passing the output of `A(x)` is consistent. Applying full weights at both operator boundaries would change the weighting contract.

The PSF peak is computed from the measurement operator. The stored PSF and `psf_sum` are also read as product metadata. Keep image geometry, uv conversion, dirty-image construction, weights, and checkpoint geometry consistent.

## Input validation

Run from the repository root:

```bash
python scripts/diagnostics/check_inputs.py --data-path /absolute/path/to/data --limit 10
```

Review the reported ranges, NaN/Inf values, file matching, and shapes before starting a long run. Keep training, validation, and test dates disjoint when constructing scientific evaluation datasets.
