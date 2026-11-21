# Palette modifications

Changes relative to Google InsPIRe `acab7853` add batched table retrieval,
continuous response packing, grouped selector encryption, persistence,
height-dependent wire precision, and optimized matrix/FFT kernels.
The Palette TCP harness is maintained on the main branch.

Modified or added files:

- `BUILD.bazel`
- `MODULE.bazel`
- `MODULE.bazel.lock`
- `README.md`
- `crypto/BUILD.bazel`
- `crypto/encryption.cc`
- `crypto/encryption.h`
- `crypto/encryption_test.cc`
- `crypto/fft.h`
- `crypto/hint_computation.cc`
- `crypto/hint_computation.h`
- `crypto/hint_computation_test.cc`
- `crypto/lwes_to_rlwe.cc`
- `crypto/lwes_to_rlwe.h`
- `crypto/lwes_to_rlwe_test.cc`
- `crypto/matrix.cc`
- `crypto/matrix.h`
- `crypto/matrix_benchmark.cc`
- `crypto/matrix_test.cc`
- `crypto/pir/BUILD.bazel`
- `crypto/pir/benchmarking/BUILD.bazel`
- `crypto/pir/benchmarking/palette_workload.cc`
- `crypto/pir/benchmarking/run_pir_benchmark_suite.py`
- `crypto/pir/client/BUILD.bazel`
- `crypto/pir/client/pir_client.cc`
- `crypto/pir/client/pir_client.h`
- `crypto/pir/pir_end_to_end_real_params_test.cc`
- `crypto/pir/pir_params.h`
- `crypto/pir/pir_tall_table_test.cc`
- `crypto/pir/server/BUILD.bazel`
- `crypto/pir/server/pir_preprocessed_data.h`
- `crypto/pir/server/pir_server.cc`
- `crypto/pir/server/pir_server.h`
- `crypto/pir/server/pir_server_benchmark.cc`
- `crypto/pir/server/pir_server_persistence.cc`
- `crypto/pir/server/pir_server_test.cc`
- `crypto/pir/server/preprocessing_server.h`
- `crypto/polynomial.cc`
- `crypto/polynomial.h`
- `crypto/polynomial_benchmark.cc`
- `crypto/polynomial_fft.cc`
- `crypto/polynomial_fft.h`
- `crypto/polynomial_test.cc`
- `crypto/vpir/benchmarking/run_vpir_benchmark_suite.py`
