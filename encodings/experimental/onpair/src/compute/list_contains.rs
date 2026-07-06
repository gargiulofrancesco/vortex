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
use vortex_array::dtype::DType;
use vortex_array::scalar::Scalar;
use vortex_array::scalar_fn::fns::list_contains::ListContainsElementKernel;
use vortex_buffer::BitBuffer;
use vortex_error::VortexResult;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;

use crate::OnPair;
use crate::OnPairArraySlotsExt;
use crate::decode::collect_widened;

impl ListContainsElementKernel for OnPair {
    fn list_contains(
        list: &ArrayRef,
        element: ArrayView<'_, Self>,
        ctx: &mut ExecutionCtx,
    ) -> VortexResult<Option<ArrayRef>> {
        let Some(list_scalar) = list.as_constant() else {
            return Ok(None);
        };

        let list_scalar = list_scalar.as_list();
        let Some(elements) = list_scalar.elements() else {
            return Ok(Some(
                ConstantArray::new(null_bool(list, element), element.len()).into_array(),
            ));
        };
        if !matches!(
            list_scalar.element_dtype(),
            DType::Utf8(_) | DType::Binary(_)
        ) {
            return Ok(None);
        }

        let needles = elements.iter().filter_map(scalar_bytes).collect::<Vec<_>>();
        if needles.is_empty() {
            return Ok(Some(
                BoolArray::new(
                    BitBuffer::new_unset(element.len()),
                    element
                        .array()
                        .validity()?
                        .union_nullability(list.dtype().nullability()),
                )
                .into_array(),
            ));
        }

        let dict_offsets = collect_widened::<u32>(element.dict_offsets(), ctx)?;
        let dict = CompactDictionaryView::validate(
            element.dict_bytes().as_slice(),
            dict_offsets.as_slice(),
        )
        .map_err(|e| vortex_err!(InvalidArgument: "Invalid OnPair dictionary: {e}"))?;

        let mut queries = needles
            .iter()
            .map(|bytes| search::tokenize(bytes, dict))
            .collect::<Vec<_>>();
        queries.sort();
        queries.dedup();

        let offsets = collect_widened::<u32>(element.codes_offsets(), ctx)?;
        let code_start = offsets[0] as usize;
        let code_end = offsets[element.len()] as usize;
        vortex_ensure!(
            code_start <= code_end,
            "OnPair codes_offsets must be nondecreasing"
        );
        vortex_ensure!(
            code_end <= element.codes().len(),
            "OnPair codes_offsets end {} exceeds codes len {}",
            code_end,
            element.codes().len()
        );
        for window in offsets[..=element.len()].windows(2) {
            vortex_ensure!(
                window[0] <= window[1],
                "OnPair codes_offsets must be nondecreasing"
            );
        }
        let codes = collect_widened::<u16>(&element.codes().slice(code_start..code_end)?, ctx)?;

        let result = BitBuffer::collect_bool(element.len(), |i| {
            let start = offsets[i] as usize - code_start;
            let end = offsets[i + 1] as usize - code_start;
            let row = &codes[start..end];
            queries.iter().any(|query| search::equals(row, query))
        });

        Ok(Some(
            BoolArray::new(
                result,
                element
                    .array()
                    .validity()?
                    .union_nullability(list.dtype().nullability()),
            )
            .into_array(),
        ))
    }
}

fn scalar_bytes(scalar: &Scalar) -> Option<&[u8]> {
    match scalar.dtype() {
        DType::Utf8(_) => scalar.as_utf8().value().map(|value| value.as_bytes()),
        DType::Binary(_) => scalar.as_binary().value().map(|value| value.as_slice()),
        _ => None,
    }
}

fn null_bool(list: &ArrayRef, element: ArrayView<'_, OnPair>) -> Scalar {
    Scalar::null(DType::Bool(
        list.dtype().nullability() | element.dtype().nullability(),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::LazyLock;

    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::BoolArray;
    use vortex_array::arrays::ConstantArray;
    use vortex_array::arrays::ListArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_array::assert_arrays_eq;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::Nullability;
    use vortex_array::expr::list_contains;
    use vortex_array::expr::lit;
    use vortex_array::expr::root;
    use vortex_array::scalar::Scalar;
    use vortex_array::scalar_fn::fns::list_contains::ListContainsElementKernel;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;
    use vortex_session::VortexSession;

    use crate::OnPair;
    use crate::OnPairArray;
    use crate::compress::DEFAULT_DICT12_CONFIG;
    use crate::compress::onpair_compress;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = vortex_array::array_session();
        crate::initialize(&session);
        session
    });

    fn make_onpair(strings: &[Option<&str>], nullability: Nullability) -> OnPairArray {
        let array =
            VarBinArray::from_iter(strings.iter().copied(), DType::Utf8(nullability)).into_array();
        onpair_compress(
            &array,
            DEFAULT_DICT12_CONFIG,
            &mut SESSION.create_execution_ctx(),
        )
        .unwrap()
    }

    fn string_list(values: Vec<Scalar>, nullability: Nullability) -> Scalar {
        Scalar::list(
            Arc::new(DType::Utf8(Nullability::Nullable)),
            values,
            nullability,
        )
    }

    #[test]
    fn test_list_contains_string_literals() -> VortexResult<()> {
        let onpair = make_onpair(
            &[
                Some("alpha"),
                None,
                Some("beta"),
                Some("gamma"),
                Some("alpha"),
            ],
            Nullability::Nullable,
        );
        let list = string_list(
            vec![
                Scalar::utf8("alpha", Nullability::Nullable),
                Scalar::null(DType::Utf8(Nullability::Nullable)),
                Scalar::utf8("gamma", Nullability::Nullable),
            ],
            Nullability::Nullable,
        );

        let expr = list_contains(lit(list), root());
        let result = onpair
            .into_array()
            .apply(&expr)?
            .execute::<BoolArray>(&mut SESSION.create_execution_ctx())?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([Some(true), None, Some(false), Some(true), Some(true)]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_list_contains_empty_list() -> VortexResult<()> {
        let onpair = make_onpair(&[Some("alpha"), Some("beta")], Nullability::NonNullable);
        let list = string_list(Vec::new(), Nullability::Nullable);

        let expr = list_contains(lit(list), root());
        let result = onpair
            .into_array()
            .apply(&expr)?
            .execute::<BoolArray>(&mut SESSION.create_execution_ctx())?;
        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([Some(false), Some(false)]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_list_contains_null_list() -> VortexResult<()> {
        let onpair = make_onpair(&[Some("alpha"), Some("beta")], Nullability::NonNullable);
        let list = Scalar::null(DType::List(
            Arc::new(DType::Utf8(Nullability::Nullable)),
            Nullability::Nullable,
        ));
        let pattern = ConstantArray::new(list, onpair.len()).into_array();
        let result = <OnPair as ListContainsElementKernel>::list_contains(
            &pattern,
            onpair.as_view(),
            &mut SESSION.create_execution_ctx(),
        )?
        .expect("constant null list is handled by the OnPair kernel")
        .execute::<BoolArray>(&mut SESSION.create_execution_ctx())?;

        assert_arrays_eq!(
            &result,
            &BoolArray::from_iter([None::<bool>, None]),
            &mut SESSION.create_execution_ctx()
        );
        Ok(())
    }

    #[test]
    fn test_list_contains_non_constant_list_falls_back() -> VortexResult<()> {
        let onpair = make_onpair(&[Some("alpha"), Some("beta")], Nullability::NonNullable);
        let elements = VarBinArray::from_iter(
            [Some("alpha"), Some("beta")],
            DType::Utf8(Nullability::Nullable),
        )
        .into_array();
        let offsets = PrimitiveArray::from_iter([0u32, 1, 2]).into_array();
        let list = ListArray::try_new(elements, offsets, Validity::NonNullable)?.into_array();

        let result = <OnPair as ListContainsElementKernel>::list_contains(
            &list,
            onpair.as_view(),
            &mut SESSION.create_execution_ctx(),
        )?;

        assert!(result.is_none());
        Ok(())
    }
}
