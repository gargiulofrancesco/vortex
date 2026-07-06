// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use onpair::CompactDictionaryView;
use onpair::search;
use vortex_array::ArrayRef;
use vortex_array::ArrayView;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::builtins::ArrayBuiltins;
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::fns::binary::CompareKernel;
use vortex_array::scalar_fn::fns::operators::CompareOperator;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::OnPair;
use crate::OnPairArraySlotsExt;
use crate::decode::collect_widened;

impl CompareKernel for OnPair {
    fn compare(
        lhs: ArrayView<'_, Self>,
        rhs: &ArrayRef,
        operator: CompareOperator,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(constant) = rhs.as_constant() else {
            return Ok(None);
        };
        let needle = match constant.dtype() {
            DType::Utf8(_) => constant
                .as_utf8()
                .value()
                .map(|value| value.as_bytes().to_vec()),
            DType::Binary(_) => constant
                .as_binary()
                .value()
                .map(|value| value.as_slice().to_vec()),
            _ => return Ok(None),
        };
        let Some(needle) = needle else {
            return Ok(None);
        };

        let buffer = if needle.is_empty() {
            let lengths = lhs.uncompressed_lengths();
            match operator {
                // every value is greater than an empty string
                CompareOperator::Gte => BitBuffer::new_set(lhs.len()),
                // no value is less than an empty string
                CompareOperator::Lt => BitBuffer::new_unset(lhs.len()),
                _ => lengths
                    .binary(
                        ConstantArray::new(Scalar::zero_value(lengths.dtype()), lengths.len())
                            .into_array(),
                        operator.into(),
                    )?
                    .execute(ctx)?,
            }
        } else {
            if !matches!(operator, CompareOperator::Eq | CompareOperator::NotEq) {
                return Ok(None);
            }

            let dict_offsets = collect_widened::<u32>(lhs.dict_offsets(), ctx)?;
            let dict = CompactDictionaryView::validate(
                lhs.dict_bytes().as_slice(),
                dict_offsets.as_slice(),
            )
            .map_err(|e| vortex_err!(InvalidArgument: "Invalid OnPair dictionary: {e}"))?;
            let query = search::tokenize(&needle, dict);

            let offsets = collect_widened::<u32>(lhs.codes_offsets(), ctx)?;
            let code_start = offsets[0] as usize;
            let code_end = offsets[lhs.len()] as usize;
            vortex_ensure!(
                code_start <= code_end,
                "OnPair codes_offsets must be nondecreasing"
            );
            vortex_ensure!(
                code_end <= lhs.codes().len(),
                "OnPair codes_offsets end {} exceeds codes len {}",
                code_end,
                lhs.codes().len()
            );
            for window in offsets[..=lhs.len()].windows(2) {
                vortex_ensure!(
                    window[0] <= window[1],
                    "OnPair codes_offsets must be nondecreasing"
                );
            }
            let codes = collect_widened::<u16>(&lhs.codes().slice(code_start..code_end)?, ctx)?;

            let negated = operator == CompareOperator::NotEq;
            BitBuffer::collect_bool(lhs.len(), |i| {
                let start = offsets[i] as usize - code_start;
                let end = offsets[i + 1] as usize - code_start;
                search::equals(&codes[start..end], &query) != negated
            })
        };

        Ok(Some(
            BoolArray::new(
                buffer,
                lhs.validity()?
                    .union_nullability(constant.dtype().nullability()),
            )
            .into_array(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use rstest::rstest;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::array_session;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::builtins::ArrayBuiltins;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::fns::operators::Operator;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::compress::DEFAULT_DICT12_CONFIG;
    use crate::compress::onpair_compress;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(array_session);

    #[cfg_attr(miri, ignore)]
    #[rstest]
    #[case(Operator::Eq, [true, false, true, false])]
    #[case(Operator::NotEq, [false, true, false, true])]
    #[case(Operator::Gt, [false, true, false, true])]
    #[case(Operator::Gte, [true, true, true, true])]
    #[case(Operator::Lt, [false, false, false, false])]
    #[case(Operator::Lte, [true, false, true, false])]
    fn compare_empty_string(#[case] op: Operator, #[case] expected: [bool; 4]) -> VortexResult<()> {
        let input = VarBinArray::from_iter(
            [Some(""), Some("a"), Some(""), Some("bbb")],
            DType::Utf8(Nullability::NonNullable),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let arr = onpair_compress(input.as_array(), DEFAULT_DICT12_CONFIG, &mut ctx)?.into_array();

        let result = arr
            .binary(ConstantArray::new("", input.len()).into_array(), op)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(&result, &BoolArray::from_iter(expected), &mut ctx);
        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn compare_empty_string_nullable() -> VortexResult<()> {
        let input = VarBinArray::from_iter(
            [Some(""), None, Some("x")],
            DType::Utf8(Nullability::Nullable),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let arr = onpair_compress(input.as_array(), DEFAULT_DICT12_CONFIG, &mut ctx)?.into_array();

        let eq_empty = arr
            .clone()
            .binary(ConstantArray::new("", arr.len()).into_array(), Operator::Eq)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(
            &eq_empty,
            &BoolArray::from_iter([Some(true), None, Some(false)]),
            &mut ctx
        );

        let null_rhs =
            ConstantArray::new(Scalar::null(DType::Utf8(Nullability::Nullable)), arr.len());
        let eq_null = arr
            .binary(null_rhs.into_array(), Operator::Eq)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(
            &eq_null,
            &BoolArray::from_iter([None::<bool>, None, None]),
            &mut ctx
        );
        Ok(())
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn compare_nonempty_string_nullable() -> VortexResult<()> {
        let input = VarBinArray::from_iter(
            [Some("hello"), None, Some("world"), Some("hello")],
            DType::Utf8(Nullability::Nullable),
        );
        let mut ctx = SESSION.create_execution_ctx();
        let arr = onpair_compress(input.as_array(), DEFAULT_DICT12_CONFIG, &mut ctx)?.into_array();
        let rhs = ConstantArray::new("hello", arr.len()).into_array();

        let eq = arr
            .binary(rhs.clone(), Operator::Eq)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(
            &eq,
            &BoolArray::from_iter([Some(true), None, Some(false), Some(true)]),
            &mut ctx
        );

        let neq = arr
            .binary(rhs, Operator::NotEq)?
            .execute::<BoolArray>(&mut ctx)?;
        assert_arrays_eq!(
            &neq,
            &BoolArray::from_iter([Some(false), None, Some(true), Some(false)]),
            &mut ctx
        );
        Ok(())
    }
}
