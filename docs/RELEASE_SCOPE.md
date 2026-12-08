# Release scope and provenance

This release is a curated snapshot of the main files in the `cleaned_solarnetclean` workspace. It contains the current working copies, including edits beyond the workspace's original `1b2480b` minimal-training commit. It does not publish the full research Git history.

## Included

- The complete active `src/` Python tree: network definitions, solar losses, training model classes, operator, data transforms, checkpoint utilities, and imaging code.
- The canonical organized training runner, compatibility launcher, and editable smoke launcher.
- Four input/operator/metric diagnostic scripts and a legacy MeasurementSet converter.
- Historical configurations, a portable public imaging example, dependency requirements, and user documentation.
- The supplied draft PDF, byte-for-byte unchanged.

For the public copy, machine-specific path profiles were replaced by a relative profile, the workshop's previously implicit image geometry was made explicit, and the smoke launcher now selects `local_relative`. Scientific model, loss, operator, and loader implementations were copied unchanged. Existing source-author comments are retained.

Experimental branches, server-specific orchestration, figure archives, intermediate results, raw datasets, and checkpoint binaries are outside this release. `source_manifest.sha256` records the copied Python sources for provenance.

## Relationship to the preprint

The preprint describes a later experiment than the public workshop recipe. The distinction matters for reproducibility:

| Aspect | Included workshop snapshot | Preprint experiment |
| --- | --- | --- |
| Image geometry | 512 × 512, 4.80132 arcsec/pixel defaults | 1024 × 1024, 2.4 arcsec/pixel |
| Learned modules per outer stage | Three in the default recipe | Two |
| Frequency setup | One configurable data root | Six anchor models covering 52 frequencies |
| Epoch budgets | 50 / 50 / 50 / 25 | Frequency/stage-specific budgets and selection |
| Inference output constraint | `src/model/inference.py` clips output to nonnegative values | Draft states positivity was not imposed |
| Imaging input API | Ground-truth FITS required by the simulation loader | Scientific description separates inference inputs from evaluation targets |
| Final N4 objective and selection | Earlier aggressive booster implementation | Later physical-brightness objective and experiment-specific selection |

The included inference argument validator accepts layer counts 1, 3, and 6. Setting `layers: 2` is not sufficient to reproduce the preprint architecture. This release does not claim to contain the final experiment runner or a complete paper-reproduction package.

Exact reproduction additionally requires the matching final source/configuration snapshot, all selected per-anchor checkpoints, processed datasets, split manifests, frequency-to-anchor routing, common-restoring-beam settings, and evaluation/timing scripts. No checkpoint or data download is advertised here because none was supplied for this upload.

## Preprint integrity

File: `paper/SolarCleanNet__A_Fast_Neural_Imager_for_Full_disk_Microwave_Spectroscopy_with_FASR.pdf`

- 26 pages; 10,520,504 bytes.
- SHA-256: `dea6926d49ac18b0ba5b34f5b991bf25eca3571cc95090f2c3e56a6e18bf66f1`.
- The PDF's displayed title differs from the filename, and its author line contains “Authors.” It is explicitly presented as a draft.

## Validation boundary

Publication checks completed:

- All 34 Python source files parse and compile.
- Copied core Python files match the workspace sources byte for byte; the smoke launcher's profile change is documented above.
- YAML files parse, all four stage argument sets build successfully, and local documentation links resolve.
- Training, imaging, and input-inspection CLI help commands run successfully.
- A synthetic CPU test of the NUFFT operator passes for batch sizes one and two: complex inner-product adjointness errors were 1.793e-6 and 2.415e-7, with unit PSF-peak normalization and zero noiseless reconstruction residual within tolerance.
- The PDF checksum matches the supplied original.

Runtime checks used an existing macOS Python 3.10 environment with PyTorch 2.6.0, Lightning 2.2.0, and torchkbnufft 1.4.0. That environment emitted a torchvision image-extension compatibility warning; the tested paths completed. These checks do not certify a clean installation of the declared requirements.

Full GPU training, checkpoint inference, and the manuscript benchmarks require external data/weights and were not rerun as part of publication.
