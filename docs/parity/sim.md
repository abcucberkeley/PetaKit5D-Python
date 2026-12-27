# Differences from MATLAB: SIM reconstruction (`petakit5d.sim`)

MATLAB has no tests of `third_parties/sim3D`; the oracle cases are the port's own
(`tests/sim/test_sim_steps.py`, `tests/sim/test_sim_recon.py`): synthetic 5-phase lattice data
with a known pattern (`sim.synthetic`, also 3 phases and 3-beam), the 2020 lattice SIM data of
the demo data (5 and 3 phases) with the settings checked against the original 2020 workflow, and
GPU cases. Each case's `reason` names its row. The rows were proposed by C06 on 2026-11-19 and approved by the user on 2026-11-20; the
measured values are the largest of the cases of the row, the port's default FFT backend against
MATLAB R2024b on Linux x86-64 (GPU: an A100).

## Bit for bit

- `make_forward_separation_matrix` (fdlibm's sine and cosine, MATLAB's signed zeros: a value
  whose imaginary part is zero is real in MATLAB, so its exponential has a +0 imaginary part);
- `cylMask`, `tukwin` (MATLAB's colon), `resampleOTF` (linear: along x, then y, then z,
  `a w0 + b w1`), the apodization of `apodizeEllipse` on the lattice case;
- `imtranslate_function` for whole-voxel moves, `fminsearch` (every iterate, function value,
  iteration and evaluation count of MATLAB's traces through an output function, on five
  problems, one of them piecewise constant, where the points compared are equal);
- `deskewPhasesFrame` (deskew and rotation, single and uint16), `separatePhases`,
  `combinePhases`, and the files `simReconFrame` writes for skipped, existing, missing and
  blank data and for erosion before the reconstruction.

## Tolerances

| Row | Outputs | Tolerance | Measured | Why |
|---|---|---|---|---|
| R1 | the steps in double (`fourierShift3D` with `gpuPrecision` double, `perdecomp_3D`, `imtranslate_function` fractions, the pseudo-inverse, the 3-beam apodization window) | max <= 1e-13 of the largest value | 8.8e-16 | FFT rounding (the default backend; the exact add-on has FFTW's codelets but the same arithmetic around them), LAPACK's SVD (pinv), the order of the trilinear blend's operations |
| R1 | the steps in single (`fourierShift3D`, `perdecomp_3D` in single) | max <= 2e-6 of the largest value, relative L2 <= 1e-6 | 2.4e-7, 1.4e-7 | MATLAB's single-precision sine and cosine of the phase ramp are not the double functions rounded (1 ulp apart for 6.2 % of 200,001 probe angles); single FFT rounding |
| R2 | `Lsq_GaussianFit_3D` (and the bead centre of `sim_PSFtoOTF_gen`) | relative 1e-6 per parameter | 1.8e-9 | MATLAB sums the residuals (1.65 million for the 2020 PSF) on all its threads, the port in MATLAB's order at one thread, and exp is the C library's: the objective's last bits differ, and the simplex's path with them (fminsearch itself is bit for bit) |
| R3 | `MaskedTranslationRegistration2D_fit` and `normxcorr2_masked` in double: translation, peak, correlation image | max <= 1e-9 of the largest value | translation 3.2e-14, correlation 1.2e-14; `normxcorr2_masked` 6.4e-11 (its smallest overlaps, which nothing thresholds there) | FFT rounding in the correlation sums, divided by small overlap sums |
| R3 | the same in single (the default `gpuPrecision` of the registration) | max <= 5e-5 of the largest value, or 1e-5 | translation 4.6e-6 (1.5e-5 px), peak 7.1e-7, correlation 4.8e-6 | single precision in the sums |
| R4 | `sim_PSFtoOTF_gen` | max <= 1e-5 of the largest value, relative L2 <= 1e-5 | double 7.6e-11, 8.9e-11; single 1.0e-7, 1.6e-7; GPU 4.1e-7, 3.1e-7 | R1 and R2 together |
| R5 | `simRecon` and the files of `simReconFrame` on the CPU | max <= 2e-4 of the largest value, relative L2 <= 1e-4 | `simRecon` 2.2e-6, 3.0e-6; files 2.2e-6 (small chunks 2.2e-5, 1.1e-5; odd chunks 1.4e-5, 9.3e-6, with NaN in MATLAB's places, 21 % of the voxels; uint16 1.5e-5: +-1 in 0.2 % of the voxels); the 2020 data 1.5e-6, 8.4e-7 | R1 to R4 through the reconstruction: the refined shift vectors (R3) and the weights fitted on the overlaps move and scale the bands (more in small chunks, each refined on its own); rounding to uint16 at .5 |
| R6 | the same on a GPU (CuPy against MATLAB's gpuArray) | max <= 1e-4 of the largest value, relative L2 <= 5e-5 | 2.4e-6, 2.2e-6 (A100; the 2020 data 1.2e-6, 6.6e-7) | single precision in both, cuFFT plans (11.0.8, decision 0003) and element-wise kernels of CuPy against MATLAB's |

## The port's refusals and warnings (proposed by Y05, 2026-12-01)

| Row | What | MATLAB | The port |
|---|---|---|---|
| R7 | the parameters a wrapper does not pass on to its tasks and that change the files it makes: `simRecon_data_wrapper`'s optics (`NA_det`, `NA_ext`, `nimm`, `wvl_em`, `wvl_ext`, `w`, `apodize`, `islattice`), voxel sizes (`pxl_dim_data`, `pxl_dim_PSF`), `norientations`, `lattice_angle`, `normalize_orientations`, `Overwrite`, `Save16bit`, `flipZstack`, `maxSubVolume`, `EdgeErosion`, `ErodeMaskfile`, `SaveMaskfile`, `EdgeSoften`, `zEdgeSoften`, `Crop`, `zFlip`, `GenMaxZproj`, `ResizeImages`; `deskewPhases_data_wrapper`'s `Overwrite`, `Save16bit`, `flipZstack`, `EdgeErosion`, `ErodeMaskfile`, `SaveMaskfile`, `EdgeSoften`, `zEdgeSoften`, `Crop`, `zFlip`, `GenMaxZproj`, `ResizeImages`; `Rotate3D_data_wrapper`'s `sCMOSCameraFlip`, `Overwrite`, `flipZstack`, `Crop`, `EdgeSoften`, `zEdgeSoften`; `simReconAutomaticProcessing`'s `Overwrite`, `flipZstack`, `maxSubVolume`, `EdgeSoften`, `zEdgeSoften`, `Crop`, `zFlip`, `GenMaxZproj`, `ResizeImages` | the wrappers' function strings name only some parameters, so every file is processed with the defaults of the others and nothing is said (the lab's code as RV1 read it; the wrappers fail in today's tree before that, see the notes) | refused when given another value than the default: `SimError` `petakit5d:sim:parameterNotPassed`, naming them (and the file function that takes those it takes), before anything runs. The job settings they do not pass on (`uuid`, `maxTrialNum`, `unitWaitTime`, `masterCPU`, `CPUMaxMem`, `largeFile`, ...) are accepted; `cpusPerTask` and `jobLogDir` of the dataset wrappers and `SlurmParam` of the automatic processing, which they do not pass to the job framework as given, with a warning (`petakit5d:sim:parameterNotUsed`). The wrappers are not extended (the user, 2026-11-20) |
| R8 | a chunk of `simReconFrame` whose reconstruction fails; a stage of `simReconAutomaticProcessing` that fails (its call raises, or its tasks end without results, as a failed cluster job's do) | the chunk is left 0 and the file published (the line "chunk k failed!!!!!!!!!!!!" only), so later runs skip it; every stage is reported "Finished" (its future is not read). From the lab's code as RV1 read it, not from a case: MATLAB's runs of these wrappers fail earlier in today's tree | chunks: the same files and lines, a warning `SimWarning` `petakit5d:sim:chunksFailed` in the task's process, and the file `<name>_recon_failed_chunks.txt` beside the result it belongs to (written before the result is placed, a stale one removed only after a complete result is in place; with `Overwrite` a result that existed when the call started is replaced, as MATLAB's `movefile` does; a result another writer publishes during the call is kept), which the stage and `simRecon_data_wrapper` read, so the caller is warned in cluster mode too ("Finished ..." then a `chunksFailed` warning naming the results). Stages: "Failed <stage>: ..." and a warning `petakit5d:sim:stageFailed` with the error or the number of tasks without a result (the framework's flags and the outputs), instead of "Finished". Each of these warnings shows every time |

## The port's additions for jobs and GPUs (bug fixes, 2026-12-23)

| Row | What | MATLAB | The port |
|---|---|---|---|
| R9 | what the jobs of `simRecon_data_wrapper`, `deskewPhases_data_wrapper`, `Rotate3D_data_wrapper` and `simReconAutomaticProcessing` ask Slurm for | the site's options in the code (`--gres=gpu:1` and a partition for the reconstructions); no configuration file | the options of `config_file` (`configFile`), and for the reconstructions with `use_gpu` those of `gpu_config_file` (`GPUConfigFile`), else of `PETAKIT5D_GPU_CONFIG_FILE`'s, else of `config_file`: GPU, partition, memory, cores, as [guide/cluster.md](../guide/cluster.md) says. Before, there was no way to give them: the jobs asked for CPUs only, so that the reconstructions got no GPU and ran on the CPU without a word. GPU jobs whose file asks for no GPU are sent as they are, with the framework's warning (`petakit5d:jobs:noGPURequest`, J10) that says what to give |
| R10 | `useGPU` true where no GPU is usable (`simRecon`, `simReconFrame`, `sim_PSFtoOTF_gen` and what calls them) | on the CPU, nothing said | the same results, on the CPU too, with a `GPUFallbackWarning` that gives the reason, once per call; a call's jobs have it in their logs |
| R11 | `simReconFrame` with `EdgeErosion` above 0 and a named `ErodeMaskfile` that is not there | the file is eroded by its own edges, nothing said (a mask that is there turns that erosion off) | the file waits up to 120 s for the mask, then fails with a message that names it (`petakit5d:sim:maskGone`), as the deconvolution does (DC12); `simReconAutomaticProcessing` waits once for all files of a stage, before it sends a job, and reports the failed stage (R8). A mask that is there, no erosion, a file that makes its own mask (`SaveMaskfile`), and a file whose result is there: as before (2026-12-24) |

No voxel changes with these rows (R11 gives a result or none), nor with the OTF that is now computed once for all files of a call
that have the same PSF file and options (in each job's process and in the calling one), not once per
file. It is computed again when the file or an option changes, and dropped when the call ends. Files
without a result after all tries are named in one warning at the end of a call, as in the tools (TL1);
`pk5d` then ends with exit status 1, also after a failed stage of the automatic run and after a
warning of results whose failed chunks were left 0 (R8).

## Notes

- `simReconAutomaticProcessing` with `Streaming` takes no file younger than `unitWaitTime`, by the
  file server's times, and does not end while one is only too young: row PL2,
  [pipeline.md](pipeline.md). With deskew and reconstruction, also without `Streaming`, the port
  looks for deskewed files once more after each deskew job has ended: results that came just after a
  round's look were left without a reconstruction and without a word (a bug fix).
- `simRecon` with `wVer` 2 fails in MATLAB ("Reference to a cleared variable denom.",
  `MATLAB:refClearedVar`); the port raises the same error before computing.
- The dataset wrappers and `simReconAutomaticProcessing` fail in today's MATLAB tree (they pass
  `cpuOnlyNodes`, which the job framework no longer takes); the port runs them as written, but
  refuses the parameters they would drop (R7). Their oracle cases record MATLAB's error only;
  the port's wrappers are tested on their own, and the frame functions they run are compared
  with MATLAB's.
- An odd width or height in one chunk (the image narrower than `ChunkSize`): the chunk widened
  to an even size ends past the image, MATLAB's index error (`MATLAB:badsubscript`, outside the
  chunk's `try`), and the port's (case `frame.odd_one_chunk`). Signed integer data: the
  background subtraction sets negative values to 0, as for the other classes (`recon.int16`).
- Forked processes (`multiprocessing`'s fork start method, after the parent reconstructed): the
  reconstruction's Python thread pools are made again in the child
  (`petakit5d.core.forks.renew_in_child`), so they do not wait for threads the child does not
  have; the C++ kernels' OpenMP teams and pocketfft's pools are guarded across the fork by the
  package ([decisions/0012](../decisions/0012-fork.md)). `sim_psf_to_otf` and `sim_recon_volume`
  give the parent's results in a fork pool (tests/platform/test_fork.py).
- sim3D's reconstruction is not the original 2020 workflow's: by default each order is
  Wiener-filtered by its own OTF (`wVer` 1; the original: by the sum of the shifted OTFs, `wVer`
  0), the OTF is interpolated linearly (the original: cubic) and the masks are moved by a rounded
  copy. `simRecon` with `wVer` 0 and `gpuPrecision` double reproduces the original's result on
  the 2020 data to 2.6 % (relative L2). The port follows sim3D.
