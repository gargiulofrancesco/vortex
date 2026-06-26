// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA benchmarks for OnPair decompression.

#![expect(clippy::unwrap_used)]

#[allow(dead_code)]
mod bench_config;
mod timed_launch_strategy;

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use futures::executor::block_on;
use vortex::array::IntoArray;
use vortex::array::arrays::VarBinArray;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::error::VortexExpect;
use vortex_cuda::CudaSession;
use vortex_cuda::executor::CudaArrayExt;
use vortex_cuda_macros::cuda_available;
use vortex_cuda_macros::cuda_not_available;
use vortex_fsst::test_utils::generate_clickbench_urls;
use vortex_onpair::DEFAULT_DICT12_CONFIG;
use vortex_onpair::onpair_compress;

use crate::timed_launch_strategy::TimedLaunchStrategy;

// Bench-local size instead of the workspace 100M default: each input is a
// clickbench URL, much heavier per-element than the fixed-width primitives
// other kernels benchmark. The same data the FSST bench uses, so the two
// decoders are directly comparable.
const BENCH_SIZES: &[(usize, &str)] = &[(10_000_000, "10M")];

fn benchmark_onpair_cuda_decompress(c: &mut Criterion) {
    let mut group = c.benchmark_group("cuda");

    for &(n, len_str) in BENCH_SIZES {
        let urls = generate_clickbench_urls(n);
        let uncompressed_size: u64 = urls.iter().map(|s| s.len() as u64).sum();

        let varbin = VarBinArray::from_iter(
            urls.iter().map(|s| Some(s.as_bytes())),
            DType::Utf8(Nullability::NonNullable),
        );
        let dtype = varbin.dtype().clone();
        let len = varbin.len();
        let onpair_array = onpair_compress(&varbin, len, &dtype, DEFAULT_DICT12_CONFIG)
            .vortex_expect("onpair compress")
            .into_array();

        group.throughput(Throughput::Bytes(uncompressed_size));
        group.bench_with_input(
            BenchmarkId::new("cuda/onpair/decompress", len_str),
            &onpair_array,
            |b, onpair_array| {
                b.iter_custom(|iters| {
                    let timed = TimedLaunchStrategy::default();
                    let timer = timed.timer();

                    let mut cuda_ctx =
                        CudaSession::create_execution_ctx(&vortex_cuda::cuda_session())
                            .vortex_expect("failed to create execution context")
                            .with_launch_strategy(Arc::new(timed));

                    for _ in 0..iters {
                        block_on(onpair_array.clone().execute_cuda(&mut cuda_ctx)).unwrap();
                    }
                    Duration::from_nanos(timer.load(Ordering::Relaxed))
                });
            },
        );
    }

    group.finish();
}

criterion::criterion_group! {
    name = benches;
    config = bench_config::cuda_bench_config();
    targets = benchmark_onpair_cuda_decompress
}

#[cuda_available]
criterion::criterion_main!(benches);

#[cuda_not_available]
fn main() {}
