# Reproducing and publishing benchmarks

## Run the numerical suite

Check out the PAL commit of interest, create a clean Python environment
and install PAL from the checkout. Run the benchmark from the repository
root. The commands below are for a POSIX shell.

<!--pytest-codeblocks:skip-->

```bash
pip install -e .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GITHUB_SHA=$(git rev-parse HEAD)
mkdir -p results
python -m benchmarks.benchmark_numerical --output results/numerical.json \
    --summary results/numerical.md --plots results/convergence.html
pip freeze > results/dependencies.txt
```

Use `--smoke` for a quick functional check only. On a CUDA-capable machine,
install the GPU extra and set `PAL_USE_GPU=1` before starting Python.
For computational throughput and memory experiments, use the commands in
the repository's [benchmark README](https://github.com/ProteusLLP/proteusllp-actuarial-library/tree/main/benchmarks).

The [Numerical benchmark workflow](https://github.com/ProteusLLP/proteusllp-actuarial-library/actions/workflows/numerical-benchmark.yml)
can also be dispatched manually. GPU and large portfolio experiments
are opt-in; the workflow uploads separate CPU, GPU and supplemental
artifacts.

## Archive a reviewed run

Download the CPU or GPU artifact, retaining its original files. Review
the reference values, deterministic failures, warnings, RMSE, timing,
environment and convergence plots before preparing an archive entry.
Record any failed or omitted workloads and limitations, including those
in separately executed supplemental or portfolio profiles.

From the repository root:

<!--pytest-codeblocks:skip-->

```bash
python -m benchmarks.archive_numerical results --id pal-nb-1-example-cpu \
    --notes "Review notes, workload limitations and hardware details."
```

Run from a clean checkout; the recorded commit must identify the code that
actually produced the results. The archive command accepts only a full publication-profile result with
a known source commit, version, backend and complete replicate data.
It writes a documentation page and copies the source artifacts into a
versioned static directory. The generated manifest records SHA-256
checksums. The identifier is a unique, immutable slug; the example
identifier above is illustrative.

Review and commit the generated page and files through a pull request.
For each additional backend use a separate identifier. Keep supplemental
files with their own environment records; results from different runners
must not be presented as matched hardware measurements.

The documentation build only reads archived artifacts and never reruns
large benchmarks. GitHub Actions artifacts are temporary staging
locations, not the permanent public archive.

## Compare releases

Use the same protocol, workloads and hardware/software configuration.
Compare numerical errors independently of timing; compare MC and RQMC
using both RMSE and computational cost. Do not infer a speedup from
runs performed on non-comparable hardware, and retain adverse findings.
