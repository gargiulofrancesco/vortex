// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! CUDA executor for OnPair decompression (the "LoadPair" decoder).
//!
//! OnPair decodes to byte-packed variable-length output, so — like FSST — it
//! canonicalizes to a [`VarBinViewArray`]. The decode itself is a flat
//! token-stream kernel: a warp cooperates on a contiguous chunk of tokens,
//! gathers each token from a fixed-stride dictionary, and drains the chunk to
//! global memory with coalesced 16-byte stores. None of the per-row structure
//! reaches the kernel; the rows are reattached host-side by `build_views`.
//!
//! Two things are prepared on the host before launch:
//!
//! * The **fixed-stride dictionary**: every entry padded to a 16-byte slot
//!   indexed directly by its code, so the gather is one aligned indexed load.
//!   Narrower stride-8 / stride-4 / const variants are derived from it for the
//!   length-adaptive kernels.
//! * The **chunk offsets**: a prefix sum of each chunk's decoded byte length,
//!   telling each warp where to write.
//!
//! A per-column selector ([`select_plan`]) picks the kernel variant from the
//! dictionary's length profile and the device compute capability.

use std::fmt::Debug;
use std::sync::Arc;

use async_trait::async_trait;
use cudarc::driver::DevicePtr;
use cudarc::driver::LaunchConfig;
use cudarc::driver::PushKernelArg;
use num_traits::AsPrimitive;
use tracing::instrument;
use vortex::array::ArrayRef;
use vortex::array::Canonical;
use vortex::array::arrays::PrimitiveArray;
use vortex::array::arrays::VarBinViewArray;
use vortex::array::arrays::varbinview::BinaryView;
use vortex::array::arrays::varbinview::build_views::MAX_BUFFER_LEN;
use vortex::array::arrays::varbinview::build_views::build_views;
use vortex::array::buffer::DeviceBuffer;
use vortex::array::match_each_integer_ptype;
use vortex::buffer::Alignment;
use vortex::buffer::Buffer;
use vortex::error::VortexResult;
use vortex::error::vortex_err;
use vortex_onpair::OnPair;
use vortex_onpair::OnPairArray;
use vortex_onpair::OnPairArrayExt;
use vortex_onpair::OnPairArraySlotsExt;

use crate::CudaBufferExt;
use crate::CudaDeviceBuffer;
use crate::executor::CudaExecute;
use crate::executor::CudaExecutionCtx;

/// Fixed dictionary stride, in bytes. Every padded dictionary entry occupies
/// this many bytes so a code indexes it with a single aligned load. Matches
/// `MAX_TOKEN_SIZE` in the `onpair` codec and the `16` baked into the kernels.
const DICT_STRIDE: usize = 16;

/// Trailing slack on the output buffer. The aligned drain issues a final
/// 16-byte store per chunk that may write up to 15 bytes past the last chunk's
/// decoded length; this padding keeps that store in-bounds. The bytes are
/// sliced off before the result is returned.
const OUTPUT_TAIL_PAD: usize = 16;

/// How the dictionary is staged for a given kernel, which selects both the
/// auxiliary table built on the host and the kernel's argument list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DictLayout {
    /// Full 16-byte stride gather (`4tpt` family).
    Stride16,
    /// Length-adaptive: stride-8 for short tokens, stride-16 fallback for the
    /// long-token tail (`split8read` family).
    SplitRead8,
    /// Stride-8 only (`s8_4tpt`, dictionaries with no entry longer than 8 B).
    Stride8,
    /// Stride-4 only (`s4l1_16tpt`, no entry longer than 4 B).
    Stride4,
    /// Every entry exactly one byte (`const1`).
    Const1,
    /// Every entry exactly two bytes (`const2`).
    Const2,
}

/// A concrete kernel choice: PTX module name plus its launch geometry.
#[derive(Clone, Copy, Debug)]
struct KernelPlan {
    /// PTX module / `__global__` function name (`kernels/{name}.ptx`).
    name: &'static str,
    layout: DictLayout,
    /// Tokens per warp-chunk; also the granularity of `chunk_offsets`.
    chunk_size: usize,
    /// Warps per thread block (block dim is `block_warps * 32`).
    block_warps: u32,
}

// The eight shippable, byte-exact kernels. The selector chooses one per column.
const PLAN_4TPT: KernelPlan = KernelPlan {
    name: "onpair_shmem_4tpt",
    layout: DictLayout::Stride16,
    chunk_size: 128,
    block_warps: 16,
};
const PLAN_4TPT_B128O12: KernelPlan = KernelPlan {
    name: "onpair_shmem_4tpt_b128o12",
    layout: DictLayout::Stride16,
    chunk_size: 128,
    block_warps: 4,
};
const PLAN_SPLIT8READ: KernelPlan = KernelPlan {
    name: "onpair_shmem_4tpt_split8read",
    layout: DictLayout::SplitRead8,
    chunk_size: 128,
    block_warps: 16,
};
const PLAN_SPLIT8READ_B128O12: KernelPlan = KernelPlan {
    name: "onpair_shmem_4tpt_split8read_b128o12",
    layout: DictLayout::SplitRead8,
    chunk_size: 128,
    block_warps: 4,
};
const PLAN_S8_4TPT: KernelPlan = KernelPlan {
    name: "onpair_shmem_s8_4tpt",
    layout: DictLayout::Stride8,
    chunk_size: 128,
    block_warps: 16,
};
const PLAN_S4L1_16TPT: KernelPlan = KernelPlan {
    name: "onpair_shmem_s4l1_16tpt",
    layout: DictLayout::Stride4,
    chunk_size: 512,
    block_warps: 8,
};
const PLAN_CONST1: KernelPlan = KernelPlan {
    name: "onpair_shmem_const1",
    layout: DictLayout::Const1,
    chunk_size: 512,
    block_warps: 16,
};
const PLAN_CONST2: KernelPlan = KernelPlan {
    name: "onpair_shmem_const2",
    layout: DictLayout::Const2,
    chunk_size: 256,
    block_warps: 16,
};

/// Compute-capability major version at or above which we treat the device as
/// Blackwell-class and use the 128-thread (`b128o12`) tunings.
const BLACKWELL_CC_MAJOR: i32 = 10;

/// Select the decode kernel from the dictionary length profile and the device
/// compute capability. Mirrors the validated LoadPair selector: degenerate
/// short-token dictionaries take a dedicated early-exit kernel, and the general
/// case dispatches per architecture, narrowing the gather (`split8read`) only
/// where short tokens dominate and the table fits the binding cache level.
fn select_plan(lens_table: &[u8], codes: &[u16], cc_major: i32) -> KernelPlan {
    if !lens_table.is_empty() && lens_table.iter().all(|&l| l == 1) {
        return PLAN_CONST1;
    }
    if !lens_table.is_empty() && lens_table.iter().all(|&l| l == 2) {
        return PLAN_CONST2;
    }

    let dict_max_len = lens_table.iter().copied().max().unwrap_or(16);
    if dict_max_len <= 4 {
        return PLAN_S4L1_16TPT;
    }
    if dict_max_len <= 8 {
        return PLAN_S8_4TPT;
    }

    let max_entries = lens_table.len();
    let frac = frac_le8(codes, lens_table);
    if cc_major >= BLACKWELL_CC_MAJOR {
        // Blackwell: split8read down to a 0.70 short-token fraction, and across
        // dictionaries up to 16384 entries (128 KB stride-8 table fits L1).
        if max_entries <= 16384 && frac >= 0.70 {
            PLAN_SPLIT8READ_B128O12
        } else {
            PLAN_4TPT_B128O12
        }
    } else {
        // Hopper / Ampere: split8read only for small bits-12 dictionaries that
        // are almost entirely short tokens; otherwise the robust 4tpt default.
        if max_entries <= 4096 && frac >= 0.90 {
            PLAN_SPLIT8READ
        } else {
            PLAN_4TPT
        }
    }
}

/// Token-weighted fraction of tokens whose dictionary entry is at most 8 bytes.
/// One pass over the code stream; cheap relative to the decode.
fn frac_le8(codes: &[u16], lens_table: &[u8]) -> f32 {
    if codes.is_empty() {
        return 0.0;
    }
    let le8 = codes
        .iter()
        .filter(|&&c| lens_table[c as usize] <= 8)
        .count();
    le8 as f32 / codes.len() as f32
}

/// Widen a canonicalized `codes` child to a contiguous `u16` array.
fn widen_codes(codes: &PrimitiveArray) -> Vec<u16> {
    match_each_integer_ptype!(codes.ptype(), |P| {
        codes
            .as_slice::<P>()
            .iter()
            .map(|&v| AsPrimitive::<u16>::as_(v))
            .collect()
    })
}

/// Build the fixed-16-byte-stride dictionary plus the per-entry length table
/// from the codec's variable-length `dict_bytes` blob and `dict_offsets`.
fn build_dict_padded(dict_offsets: &PrimitiveArray, dict_bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
    match_each_integer_ptype!(dict_offsets.ptype(), |P| {
        let offsets = dict_offsets.as_slice::<P>();
        let dict_size = offsets.len().saturating_sub(1);
        let mut padded = vec![0u8; dict_size * DICT_STRIDE];
        let mut lens = vec![0u8; dict_size];
        for i in 0..dict_size {
            let start = AsPrimitive::<usize>::as_(offsets[i]);
            let end = AsPrimitive::<usize>::as_(offsets[i + 1]);
            let len = end - start;
            padded[i * DICT_STRIDE..i * DICT_STRIDE + len].copy_from_slice(&dict_bytes[start..end]);
            lens[i] = u8::try_from(len).unwrap_or(u8::MAX);
        }
        (padded, lens)
    })
}

/// Derive a fixed-`stride` dictionary (`stride` ∈ {1, 2, 4, 8}) from the
/// stride-16 table, keeping the first `min(len, stride)` bytes of each entry.
fn derive_dict(dict_padded: &[u8], lens_table: &[u8], stride: usize) -> Vec<u8> {
    let mut out = vec![0u8; lens_table.len() * stride];
    for (i, &len) in lens_table.iter().enumerate() {
        let n = usize::from(len).min(stride);
        let src = i * DICT_STRIDE;
        out[i * stride..i * stride + n].copy_from_slice(&dict_padded[src..src + n]);
    }
    out
}

/// Prefix sum of each `chunk_size`-token chunk's decoded byte length; entry `c`
/// is the output byte offset where chunk `c` begins.
fn build_chunk_offsets(codes: &[u16], lens_table: &[u8], chunk_size: usize) -> Vec<u64> {
    let total_chunks = codes.len().div_ceil(chunk_size);
    let mut offsets = Vec::with_capacity(total_chunks + 1);
    offsets.push(0u64);
    let mut acc = 0u64;
    for chunk in codes.chunks(chunk_size) {
        for &code in chunk {
            acc += u64::from(lens_table[code as usize]);
        }
        offsets.push(acc);
    }
    offsets
}

/// Grid/block geometry for a warp-per-chunk kernel. Shared memory is static
/// inside the kernel, so no dynamic shared bytes are requested.
fn launch_config(total_tokens: usize, chunk_size: usize, block_warps: u32) -> LaunchConfig {
    let total_chunks = total_tokens.div_ceil(chunk_size);
    LaunchConfig {
        grid_dim: (
            u32::try_from(total_chunks.div_ceil(block_warps as usize)).unwrap_or(u32::MAX),
            1,
            1,
        ),
        block_dim: (block_warps * 32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// CUDA decoder for OnPair.
#[derive(Debug)]
pub(crate) struct OnPairExecutor;

impl OnPairExecutor {
    fn try_specialize(array: ArrayRef) -> Option<OnPairArray> {
        array.try_downcast::<OnPair>().ok()
    }
}

#[async_trait]
impl CudaExecute for OnPairExecutor {
    #[instrument(level = "trace", skip_all, fields(executor = ?self))]
    async fn execute(
        &self,
        array: ArrayRef,
        ctx: &mut CudaExecutionCtx,
    ) -> VortexResult<Canonical> {
        let op = Self::try_specialize(array).ok_or_else(|| vortex_err!("Expected OnPairArray"))?;

        let dtype = op.dtype().clone();
        let validity = op.array_validity();
        let num_rows = op.len();

        if op.is_empty() || validity.definitely_all_null() {
            let empty = unsafe {
                VarBinViewArray::new_unchecked(
                    Buffer::<BinaryView>::zeroed(num_rows),
                    Arc::from([]),
                    dtype,
                    validity,
                )
            };
            return Ok(Canonical::VarBinView(empty));
        }

        // Per-row decoded lengths size the output and rebuild the views.
        let lens = op
            .uncompressed_lengths()
            .clone()
            .execute::<PrimitiveArray>(ctx.execution_ctx())?;
        let total_size: usize = match_each_integer_ptype!(lens.ptype(), |P| {
            lens.as_slice::<P>()
                .iter()
                .map(|&l| AsPrimitive::<usize>::as_(l))
                .sum()
        });

        // `codes_offsets` may be a sliced/filtered view; its first and last
        // entries bound this array's contiguous run of codes. Slice the `codes`
        // child to that window so a sliced array stages only its own tokens.
        let codes_offsets = op
            .codes_offsets()
            .clone()
            .execute::<PrimitiveArray>(ctx.execution_ctx())?;
        let (code_start, code_end) = match_each_integer_ptype!(codes_offsets.ptype(), |P| {
            let s = codes_offsets.as_slice::<P>();
            (
                AsPrimitive::<usize>::as_(s[0]),
                AsPrimitive::<usize>::as_(s[num_rows]),
            )
        });
        let codes = op
            .codes()
            .slice(code_start..code_end)?
            .execute::<PrimitiveArray>(ctx.execution_ctx())?;
        let codes_u16 = widen_codes(&codes);

        let dict_offsets = op
            .dict_offsets()
            .clone()
            .execute::<PrimitiveArray>(ctx.execution_ctx())?;
        let (dict_padded, lens_table) =
            build_dict_padded(&dict_offsets, op.dict_bytes().as_slice());

        let cc_major = ctx
            .stream()
            .context()
            .compute_capability()
            .map(|(major, _)| major)
            .unwrap_or(0);
        let plan = select_plan(&lens_table, &codes_u16, cc_major);

        let host_bytes = decode(ctx, codes_u16, dict_padded, lens_table, plan, total_size).await?;

        let (buffers, views) = match_each_integer_ptype!(lens.ptype(), |P| {
            build_views(
                0,
                MAX_BUFFER_LEN,
                host_bytes.into_mut(),
                lens.as_slice::<P>(),
            )
        });

        Ok(Canonical::VarBinView(unsafe {
            VarBinViewArray::new_unchecked(views, Arc::from(buffers), dtype, validity)
        }))
    }
}

/// Stage the chosen kernel's inputs to the device, launch it, and copy the
/// byte-packed output back to the host (trimmed of its drain padding).
async fn decode(
    ctx: &mut CudaExecutionCtx,
    codes_u16: Vec<u16>,
    dict_padded: Vec<u8>,
    lens_table: Vec<u8>,
    plan: KernelPlan,
    total_size: usize,
) -> VortexResult<Buffer<u8>> {
    let total_tokens = codes_u16.len();
    let total_tokens_u64 = total_tokens as u64;

    // The drain's 16-byte body stores require a 16-aligned base; CUDA's
    // allocator over-aligns, so this only documents the kernel contract.
    let device_output = ctx.device_alloc::<u8>(total_size + OUTPUT_TAIL_PAD)?;
    let (output_base_ptr, _) = device_output.device_ptr(ctx.stream());
    assert_eq!(
        output_base_ptr % DICT_STRIDE as u64,
        0,
        "OnPair device output base not 16-aligned: {output_base_ptr:#x}",
    );

    let cuda_function = ctx.load_function(plan.name, &[])?;
    let cfg = launch_config(total_tokens, plan.chunk_size, plan.block_warps);

    match plan.layout {
        DictLayout::Stride16 | DictLayout::Stride8 | DictLayout::Stride4 => {
            let stride = match plan.layout {
                DictLayout::Stride16 => DICT_STRIDE,
                DictLayout::Stride8 => 8,
                _ => 4,
            };
            let dict_host = if plan.layout == DictLayout::Stride16 {
                dict_padded
            } else {
                derive_dict(&dict_padded, &lens_table, stride)
            };
            let chunk_offsets = build_chunk_offsets(&codes_u16, &lens_table, plan.chunk_size);

            let (codes_dev, chunk_dev, dict_dev, lens_dev) = futures::try_join!(
                ctx.copy_to_device(codes_u16)?,
                ctx.copy_to_device(chunk_offsets)?,
                ctx.copy_to_device(dict_host)?,
                ctx.copy_to_device(lens_table)?,
            )?;

            let codes_view = codes_dev.cuda_view::<u16>()?;
            let chunk_view = chunk_dev.cuda_view::<u64>()?;
            let dict_view = dict_dev.cuda_view::<u8>()?;
            let lens_view = lens_dev.cuda_view::<u8>()?;

            ctx.launch_kernel_config(&cuda_function, cfg, total_tokens, |args| {
                args.arg(&codes_view)
                    .arg(&chunk_view)
                    .arg(&dict_view)
                    .arg(&lens_view)
                    .arg(&device_output)
                    .arg(&total_tokens_u64);
            })?;
        }
        DictLayout::SplitRead8 => {
            let dict_s8 = derive_dict(&dict_padded, &lens_table, 8);
            let chunk_offsets = build_chunk_offsets(&codes_u16, &lens_table, plan.chunk_size);

            let (codes_dev, chunk_dev, s8_dev, padded_dev, lens_dev) = futures::try_join!(
                ctx.copy_to_device(codes_u16)?,
                ctx.copy_to_device(chunk_offsets)?,
                ctx.copy_to_device(dict_s8)?,
                ctx.copy_to_device(dict_padded)?,
                ctx.copy_to_device(lens_table)?,
            )?;

            let codes_view = codes_dev.cuda_view::<u16>()?;
            let chunk_view = chunk_dev.cuda_view::<u64>()?;
            let s8_view = s8_dev.cuda_view::<u8>()?;
            let padded_view = padded_dev.cuda_view::<u8>()?;
            let lens_view = lens_dev.cuda_view::<u8>()?;

            ctx.launch_kernel_config(&cuda_function, cfg, total_tokens, |args| {
                args.arg(&codes_view)
                    .arg(&chunk_view)
                    .arg(&s8_view)
                    .arg(&padded_view)
                    .arg(&lens_view)
                    .arg(&device_output)
                    .arg(&total_tokens_u64);
            })?;
        }
        DictLayout::Const1 | DictLayout::Const2 => {
            let stride = if plan.layout == DictLayout::Const1 {
                1
            } else {
                2
            };
            let dict_host = derive_dict(&dict_padded, &lens_table, stride);

            let (codes_dev, dict_dev) = futures::try_join!(
                ctx.copy_to_device(codes_u16)?,
                ctx.copy_to_device(dict_host)?,
            )?;

            let codes_view = codes_dev.cuda_view::<u16>()?;
            let dict_view = dict_dev.cuda_view::<u8>()?;

            ctx.launch_kernel_config(&cuda_function, cfg, total_tokens, |args| {
                args.arg(&codes_view)
                    .arg(&dict_view)
                    .arg(&device_output)
                    .arg(&total_tokens_u64);
            })?;
        }
    }

    let host_bytes = CudaDeviceBuffer::new(device_output)
        .copy_to_host(Alignment::new(1))?
        .await?;
    Ok(host_bytes.slice(0..total_size))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use vortex::array::IntoArray;
    use vortex::array::arrays::VarBinArray;
    use vortex::array::assert_arrays_eq;
    use vortex::dtype::DType;
    use vortex::dtype::Nullability;
    use vortex::error::VortexExpect;
    use vortex_array::VortexSessionExecute;
    use vortex_onpair::DEFAULT_DICT12_CONFIG;
    use vortex_onpair::onpair_compress;

    use super::*;
    use crate::CanonicalCudaExt;
    use crate::session::CudaSession;

    /// Selector is a pure function — exercise its branches without a GPU.
    #[test]
    fn select_plan_branches() {
        assert_eq!(
            select_plan(&[1, 1, 1], &[0, 1, 2], 9).name,
            PLAN_CONST1.name
        );
        assert_eq!(select_plan(&[2, 2], &[0, 1], 9).name, PLAN_CONST2.name);
        assert_eq!(select_plan(&[3, 4, 2], &[0], 9).name, PLAN_S4L1_16TPT.name);
        assert_eq!(select_plan(&[5, 8, 7], &[0], 9).name, PLAN_S8_4TPT.name);
        // General case: short-token text picks split8read; long tokens stay 4tpt.
        assert_eq!(
            select_plan(&[3, 16], &[0, 0, 0, 0], 9).name,
            PLAN_SPLIT8READ.name
        );
        assert_eq!(select_plan(&[16, 16], &[0, 1], 9).name, PLAN_4TPT.name);
        // Blackwell uses the b128o12 tunings.
        assert_eq!(
            select_plan(&[3, 16], &[0, 0, 0, 0], 10).name,
            PLAN_SPLIT8READ_B128O12.name
        );
        assert_eq!(
            select_plan(&[16, 16], &[0, 1], 10).name,
            PLAN_4TPT_B128O12.name
        );
    }

    #[rstest]
    #[case::non_null(
        vec![Some(&b"the quick brown fox"[..]),
             Some(&b"jumps over the lazy dog"[..]),
             Some(&b"hello world"[..]),
             Some(&b"vortex onpair test string"[..])],
        Nullability::NonNullable,
    )]
    #[case::partial_nulls(
        vec![Some(&b"alpha"[..]), None, Some(&b"gamma"[..]), None, Some(&b"epsilon"[..])],
        Nullability::Nullable,
    )]
    #[case::all_nulls(vec![None, None, None, None, None], Nullability::Nullable)]
    #[crate::test]
    async fn cuda_onpair_roundtrip(
        #[case] strings: Vec<Option<&'static [u8]>>,
        #[case] nullability: Nullability,
    ) -> VortexResult<()> {
        let mut ctx = vortex_array::array_session().create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let varbin = VarBinArray::from_iter(strings, DType::Binary(nullability));
        let dtype = varbin.dtype().clone();
        let len = varbin.len();
        let onpair = onpair_compress(&varbin, len, &dtype, DEFAULT_DICT12_CONFIG)?.into_array();

        let gpu_result = OnPairExecutor
            .execute(onpair.clone(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host()
            .await?
            .into_array();

        assert_arrays_eq!(onpair, gpu_result, &mut ctx);
        Ok(())
    }

    /// Larger input exercises the multi-block grid and the split8read path on
    /// natural-text-shaped data.
    #[crate::test]
    async fn cuda_onpair_roundtrip_large() -> VortexResult<()> {
        let mut ctx = vortex_array::array_session().create_execution_ctx();
        let mut cuda_ctx = CudaSession::create_execution_ctx(&crate::cuda_session())
            .vortex_expect("failed to create execution context");

        let strings: Vec<Option<Vec<u8>>> = (0..50_000)
            .map(|i| Some(format!("https://example.com/path/{i}?q={}", i % 97).into_bytes()))
            .collect();
        let varbin = VarBinArray::from_iter(
            strings.iter().map(|s| s.as_deref()),
            DType::Utf8(Nullability::NonNullable),
        );
        let dtype = varbin.dtype().clone();
        let len = varbin.len();
        let onpair = onpair_compress(&varbin, len, &dtype, DEFAULT_DICT12_CONFIG)?.into_array();

        let gpu_result = OnPairExecutor
            .execute(onpair.clone(), &mut cuda_ctx)
            .await
            .vortex_expect("GPU decompression failed")
            .into_host()
            .await?
            .into_array();

        assert_arrays_eq!(onpair, gpu_result, &mut ctx);
        Ok(())
    }
}
