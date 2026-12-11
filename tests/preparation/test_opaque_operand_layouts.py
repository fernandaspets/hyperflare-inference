# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Layout constraints materialize a shared opaque-call operand once."""

import pytest
import sympy
import torch
from torch._inductor import ir, lowering
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops as _ops
from torch.utils._pytree import tree_flatten

from ignition import runtime_patches
from ignition.preparation import compilation


def _graph(opaque=True, *, mutable=False):
    fx = torch.fx.Graph()
    source, output = fx.placeholder('source'), fx.placeholder('output')
    arguments = ([], [source], 0) if mutable else ([source], [output], 0)
    operation = (fx.call_function(torch.ops.flare.storage_call.default, arguments) if opaque
                 else fx.call_function(torch.ops.aten.sin.default, (source,)))
    fx.output(())
    graph = GraphLowering(torch.fx.GraphModule({}, fx), example_inputs=[], is_inference=True)
    graph.current_node = operation
    return graph


def _pointwise(shape=(4, 8)):
    return ir.Pointwise.create(device=torch.device('cpu'), dtype=torch.bfloat16,
        inner_fn=lambda index: _ops.constant(1., torch.bfloat16),
        ranges=[sympy.Integer(size) for size in shape])


def _wire_fx_graph(build_fx, *, shape=(4, 8)):
    """Build an FX graph with a pointwise producer and bind its IR nodes into GraphLowering.env."""
    fx = torch.fx.Graph()
    inp = fx.placeholder('inp')
    out = fx.placeholder('out')
    prod = fx.call_function(torch.ops.aten.add.Tensor, (inp, 1.0))
    view_nodes, calls = build_fx(fx, prod, out)
    fx.output(())
    graph = GraphLowering(torch.fx.GraphModule({}, fx), example_inputs=[], is_inference=True)
    graph.current_node = calls[0]
    with V.set_graph_handler(graph):
        source = _pointwise(shape)
        source.data.data._post_init_setattr('origin_node', prod)
        graph.env[prod] = source
        operands = {}
        for key, fx_node, make_ir in view_nodes:
            ir_node = make_ir(source, operands)
            graph.env[fx_node] = ir_node
            operands[key] = ir_node
    return graph, source, operands, calls


def _invocation(fn):
    _, tree = tree_flatten(((None, None), {}))
    return compilation._Invocation(fn, [None, None], tree, [(0, False, 0, None), (1, True, 0, None)])


def _mutating_invocation(fn):
    _, tree = tree_flatten(((None,), {}))
    return compilation._Invocation(fn, [None], tree, [(0, True, 0, None)])


def _two_read_invocation(fn):
    _, tree = tree_flatten(((None, None, None), {}))
    return compilation._Invocation(
        fn, [None, None, None], tree, [(0, False, 0, None), (1, False, 1, None), (2, True, 0, None)]
    )


@pytest.mark.parametrize('mutable', [False, True])
def test_repeated_opaque_consumers_materialize_pointwise_once(mutable):
    runtime_patches.apply()
    graph = _graph(mutable=mutable)
    fake = torch.empty_strided((4, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        source = _pointwise()
        results = [lowering.constrain_to_fake_tensor(source, fake) for _ in range(3)]
        assert len(graph.buffers) == 1
        assert len({result.get_name() for result in results}) == 1
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert all(tuple(result.get_stride()) == fake.stride() for result in results)


def test_nonopaque_pointwise_keeps_existing_constraint_behavior():
    runtime_patches.apply()
    graph = _graph(opaque=False)
    fake = torch.empty_strided((4, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        source = _pointwise()
        results = [lowering.constrain_to_fake_tensor(source, fake) for _ in range(3)]
        assert len(graph.buffers) == 3
        assert len({result.get_name() for result in results}) == 3
        assert isinstance(source.data.data, ir.Pointwise)


def test_realized_views_preserve_aliases_and_incompatible_strides_still_copy():
    runtime_patches.apply()
    graph = _graph()
    with V.set_graph_handler(graph):
        source = _pointwise()
        source.realize()
        ir.ExternKernel.require_exact_strides(source, [8, 1])
        view = ir.ReinterpretView(data=source.data,
            layout=ir.FixedLayout(torch.device('cpu'), torch.bfloat16, size=[4, 4], stride=[8, 2], offset=0))
        fake = torch.empty_strided((4, 4), (8, 2), dtype=torch.bfloat16, device='meta')
        same = lowering.constrain_to_fake_tensor(view, fake)
        assert same.get_name() == source.get_name()
        assert tuple(same.get_stride()) == (8, 2)
        assert len(graph.buffers) == 1
        packed = torch.empty_strided((4, 4), (4, 1), dtype=torch.bfloat16, device='meta')
        copied = lowering.constrain_to_fake_tensor(view, packed)
        assert copied.get_name() != source.get_name()
        assert tuple(copied.get_stride()) == (4, 1)
        assert tuple(view.get_stride()) == (8, 2)
        assert len(graph.buffers) == 2


def test_absent_fake_operand_does_not_materialize_pointwise():
    runtime_patches.apply()
    graph = _graph()
    with V.set_graph_handler(graph):
        source = _pointwise()
        assert lowering.constrain_to_fake_tensor(source, None) is source
        assert isinstance(source.data.data, ir.Pointwise)
        assert not graph.buffers


@pytest.mark.parametrize('kind', ['permute', 'reshape', 'expand', 'direct_dtype_view'])
def test_non_shrinking_views_realize_base_once_and_share_reinterpret_view(kind):
    runtime_patches.apply()
    graph = _graph()
    shape = (1, 8) if kind == 'expand' else (4, 8)
    with V.set_graph_handler(graph):
        source = _pointwise(shape)
        if kind == 'permute':
            operand = lowering.permute(source, [1, 0])
            fake = torch.empty_strided((8, 4), (1, 8), dtype=torch.bfloat16, device='meta')
        elif kind == 'reshape':
            operand = lowering.view(source, [32])
            fake = torch.empty_strided((32,), (1,), dtype=torch.bfloat16, device='meta')
        elif kind == 'expand':
            operand = lowering.expand(source, [4, 8])
            fake = torch.empty_strided((4, 8), (0, 1), dtype=torch.bfloat16, device='meta')
        else:
            operand = lowering._view_dtype(source, torch.int16)
            fake = torch.empty_strided((4, 8), (8, 1), dtype=torch.int16, device='meta')
        results = [lowering.constrain_to_fake_tensor(operand, fake) for _ in range(3)]
        assert len(graph.buffers) == 1
        assert len({result.get_name() for result in results}) == 1
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert all(tuple(result.get_stride()) == fake.stride() for result in results)
        assert all(result.get_dtype() == fake.dtype for result in results)
        assert all(int(result.get_layout().offset) == 0 for result in results)


@pytest.mark.parametrize('mutable', [False, True])
@pytest.mark.parametrize('kind', ['slice', 'offset_slice', 'chained_view', 'slice_over_dtype_view', 'diagonal'])
def test_repeated_opaque_consumers_share_compact_shrinking_view_without_realizing_base(mutable, kind):
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        if kind == 'slice':
            v = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
            views = [('v', v, lambda s, _: lowering.slice_(s, 0, 0, 1))]
        elif kind == 'offset_slice':
            v = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 1, 3))
            views = [('v', v, lambda s, _: lowering.slice_(s, 0, 1, 3))]
        elif kind == 'chained_view':
            sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
            v = fx.call_function(torch.ops.aten.view.default, (sl, [8]))
            views = [
                ('sl', sl, lambda s, _: lowering.slice_(s, 0, 0, 1)),
                ('v', v, lambda _, ops: lowering.view(ops['sl'], [8])),
            ]
        elif kind == 'slice_over_dtype_view':
            dv = fx.call_function(torch.ops.aten.view.dtype, (prod, torch.int16))
            v = fx.call_function(torch.ops.aten.slice.Tensor, (dv, 0, 1, 3))
            views = [
                ('dv', dv, lambda s, _: lowering._view_dtype(s, torch.int16)),
                ('v', v, lambda _, ops: lowering.slice_(ops['dv'], 0, 1, 3)),
            ]
        else:
            v = fx.call_function(torch.ops.aten.diagonal.default, (prod,))
            views = [('v', v, lambda s, _: lowering.diagonal(s))]
        args = ([], [v], 0) if mutable else ([v], [out], 0)
        calls = [fx.call_function(torch.ops.flare.storage_call.default, args) for _ in range(3)]
        return views, calls

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    if kind == 'slice':
        fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
        expected_size = [1, 8]
    elif kind == 'offset_slice':
        fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
        expected_size = [2, 8]
    elif kind == 'chained_view':
        fake = torch.empty_strided((8,), (1,), dtype=torch.bfloat16, device='meta')
        expected_size = [8]
    elif kind == 'slice_over_dtype_view':
        fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.int16, device='meta')
        expected_size = [2, 8]
    else:
        fake = torch.empty_strided((4,), (9,), dtype=torch.bfloat16, device='meta')
        expected_size = [4]

    with V.set_graph_handler(graph):
        results = []
        for call in calls:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operands['v'], fake))
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == expected_size
        assert len({result.get_name() for result in results}) == 1
        assert isinstance(source.data.data, ir.Pointwise)
        assert all(tuple(result.get_stride()) == fake.stride() for result in results)
        assert all(result.get_dtype() == fake.dtype for result in results)


@pytest.mark.parametrize('kind', ['permute', 'slice'])
def test_nonopaque_view_wrapped_pointwise_keeps_existing_constraint_behavior(kind):
    runtime_patches.apply()
    if kind == 'permute':
        graph = _graph(opaque=False)
        fake = torch.empty_strided((8, 4), (1, 8), dtype=torch.bfloat16, device='meta')
        with V.set_graph_handler(graph):
            source = _pointwise()
            operand = lowering.permute(source, [1, 0])
            results = [lowering.constrain_to_fake_tensor(operand, fake) for _ in range(3)]
            assert len(graph.buffers) == 3
            assert len({result.get_name() for result in results}) == 3
            assert isinstance(source.data.data, ir.Pointwise)
        return

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        calls = [fx.call_function(torch.ops.aten.sin.default, (sl,)) for _ in range(3)]
        return [('sl', sl, lambda s, _: lowering.slice_(s, 0, 0, 1))], calls

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        results = []
        for call in calls:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operands['sl'], fake))
        assert len(graph.buffers) == 3
        assert len({result.get_name() for result in results}) == 3
        assert isinstance(source.data.data, ir.Pointwise)


def test_absent_fake_view_wrapped_operand_does_not_materialize_pointwise():
    runtime_patches.apply()
    graph = _graph()
    with V.set_graph_handler(graph):
        source = _pointwise()
        operand = lowering.slice_(source, 0, 0, 1)
        assert lowering.constrain_to_fake_tensor(operand, None) is operand
        assert isinstance(source.data.data, ir.Pointwise)
        assert not graph.buffers


@pytest.mark.parametrize('kind', ['permute', 'strided_slice'])
def test_single_incompatible_stride_view_fuses_into_one_buffer_without_realizing_base(kind):
    runtime_patches.apply()
    if kind == 'permute':
        graph = _graph()
        with V.set_graph_handler(graph):
            source = _pointwise()
            operand = lowering.permute(source, [1, 0])
            packed_fake = torch.empty_strided((8, 4), (4, 1), dtype=torch.bfloat16, device='meta')
            copied = lowering.constrain_to_fake_tensor(operand, packed_fake)
            assert isinstance(source.data.data, ir.Pointwise)
            assert len(graph.buffers) == 1
            assert list(graph.buffers[0].get_size()) == [8, 4]
            assert tuple(copied.get_stride()) == (4, 1)
        return

    def build_fx(fx, prod, out):
        strided = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 1, 0, 8, 2))
        other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([strided], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([other], [out], 1))
        return [
            ('strided', strided, lambda s, _: lowering.slice_(s, 1, 0, 8, 2)),
            ('other', other, lambda s, _: lowering.slice_(s, 0, 0, 1)),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    packed_fake = torch.empty_strided((4, 4), (4, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        copied = lowering.constrain_to_fake_tensor(operands['strided'], packed_fake)
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == [4, 4]
        assert tuple(copied.get_stride()) == (4, 1)


def test_single_consumer_small_slice_of_large_pointwise_does_not_realize_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        last = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 4095, 4096))
        call = fx.call_function(torch.ops.flare.storage_call.default, ([last], [out], 0))
        return [('last', last, lambda s, _: lowering.slice_(s, 0, 4095, 4096))], [call]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(4096, 8))
    fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        result = lowering.constrain_to_fake_tensor(operands['last'], fake)
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == [1, 8]
        assert tuple(result.get_stride()) == (8, 1)


def test_incompatible_strides_on_sibling_view_wrapped_pointwise_materializes_base_once_and_copies():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        strided = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 1, 0, 8, 2))
        other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([strided], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([strided], [out], 1))
        c3 = fx.call_function(torch.ops.flare.storage_call.default, ([other], [out], 2))
        return [
            ('strided', strided, lambda s, _: lowering.slice_(s, 1, 0, 8, 2)),
            ('other', other, lambda s, _: lowering.slice_(s, 0, 0, 1)),
        ], [c1, c2, c3]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    matching_fake = torch.empty_strided((4, 4), (8, 2), dtype=torch.bfloat16, device='meta')
    packed_fake = torch.empty_strided((4, 4), (4, 1), dtype=torch.bfloat16, device='meta')
    other_fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        aliased = lowering.constrain_to_fake_tensor(operands['strided'], matching_fake)
        graph.current_node = calls[1]
        copied = lowering.constrain_to_fake_tensor(operands['strided'], packed_fake)
        graph.current_node = calls[2]
        sibling = lowering.constrain_to_fake_tensor(operands['other'], other_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert aliased.get_name() == source.get_name()
        assert sibling.get_name() == source.get_name()
        assert tuple(aliased.get_stride()) == (8, 2)
        assert copied.get_name() != source.get_name()
        assert tuple(copied.get_stride()) == (4, 1)
        assert len(graph.buffers) == 2


@pytest.mark.parametrize('mutable', [False, True])
@pytest.mark.parametrize('kind', ['slice', 'slice_over_dtype_view'])
def test_sibling_and_post_realize_views_share_single_materialized_pointwise(mutable, kind):
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        base = fx.call_function(torch.ops.aten.view.dtype, (prod, torch.int16)) if kind == 'slice_over_dtype_view' else prod
        first = fx.call_function(torch.ops.aten.slice.Tensor, (base, 0, 0, 1))
        second = fx.call_function(torch.ops.aten.slice.Tensor, (base, 0, 1, 3))
        args1 = ([], [first], 0) if mutable else ([first], [out], 0)
        args2 = ([], [second], 1) if mutable else ([second], [out], 1)
        c1 = fx.call_function(torch.ops.flare.storage_call.default, args1)
        c2 = fx.call_function(torch.ops.flare.storage_call.default, args2)
        views = []
        if kind == 'slice_over_dtype_view':
            views.append(('base', base, lambda s, _: lowering._view_dtype(s, torch.int16)))
            views.append(('first', first, lambda _, ops: lowering.slice_(ops['base'], 0, 0, 1)))
            views.append(('second', second, lambda _, ops: lowering.slice_(ops['base'], 0, 1, 3)))
        else:
            views.append(('first', first, lambda s, _: lowering.slice_(s, 0, 0, 1)))
            views.append(('second', second, lambda s, _: lowering.slice_(s, 0, 1, 3)))
        return views, [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    dtype = torch.int16 if kind == 'slice_over_dtype_view' else torch.bfloat16
    first_fake = torch.empty_strided((1, 8), (8, 1), dtype=dtype, device='meta')
    second_fake = torch.empty_strided((2, 8), (8, 1), dtype=dtype, device='meta')
    third_fake = torch.empty_strided((1, 8), (8, 1), dtype=dtype, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        first_result = lowering.constrain_to_fake_tensor(operands['first'], first_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        post_base = lowering._view_dtype(source, torch.int16) if kind == 'slice_over_dtype_view' else source
        third = lowering.slice_(post_base, 0, 3, 4)
        graph.current_node = calls[1]
        second_result = lowering.constrain_to_fake_tensor(operands['second'], second_fake)
        third_result = lowering.constrain_to_fake_tensor(third, third_fake)
        assert len(graph.buffers) == 1
        assert {first_result.get_name(), second_result.get_name(), third_result.get_name()} == {source.get_name()}
        assert all(r.get_dtype() == dtype for r in (first_result, second_result, third_result))
        assert tuple(first_result.get_stride()) == (8, 1)
        assert tuple(second_result.get_stride()) == (8, 1)
        assert tuple(third_result.get_stride()) == (8, 1)
        assert int(first_result.get_layout().offset) == 0
        assert int(second_result.get_layout().offset) == 8
        assert int(third_result.get_layout().offset) == 24


@pytest.mark.parametrize('mutable', [False, True])
@pytest.mark.parametrize('kind', ['dtype_view_over_slice', 'diagonal_over_slice', 'dtype_view_over_expand'])
def test_inner_tensorbox_wrapping_base_view_does_not_realize_unused_base(mutable, kind):
    runtime_patches.apply()
    shape = (1, 8) if kind == 'dtype_view_over_expand' else (4, 8)

    def build_fx(fx, prod, out):
        if kind == 'dtype_view_over_slice':
            sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
            v = fx.call_function(torch.ops.aten.view.dtype, (sl, torch.int16))
            other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 3, 4))
            views = [
                ('sl', sl, lambda s, _: lowering.slice_(s, 0, 0, 1)),
                ('v', v, lambda _, ops: lowering._view_dtype(ops['sl'], torch.int16)),
                ('other', other, lambda s, _: lowering.slice_(s, 0, 3, 4)),
            ]
            sibling = other
        elif kind == 'diagonal_over_slice':
            sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 1, 4))
            v = fx.call_function(torch.ops.aten.diagonal.default, (sl,))
            other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
            views = [
                ('sl', sl, lambda s, _: lowering.slice_(s, 0, 1, 4)),
                ('v', v, lambda _, ops: lowering.diagonal(ops['sl'])),
                ('other', other, lambda s, _: lowering.slice_(s, 0, 0, 1)),
            ]
            sibling = other
        else:
            exp = fx.call_function(torch.ops.aten.expand.default, (prod, [4, 8]))
            v = fx.call_function(torch.ops.aten.view.dtype, (exp, torch.int16))
            views = [
                ('exp', exp, lambda s, _: lowering.expand(s, [4, 8])),
                ('v', v, lambda _, ops: lowering._view_dtype(ops['exp'], torch.int16)),
            ]
            sibling = None
        args0 = ([], [v], 0) if mutable else ([v], [out], 0)
        args1 = ([], [v], 1) if mutable else ([v], [out], 1)
        calls = [
            fx.call_function(torch.ops.flare.storage_call.default, args0),
            fx.call_function(torch.ops.flare.storage_call.default, args1),
        ]
        if sibling is not None:
            calls.append(fx.call_function(torch.ops.flare.storage_call.default, ([sibling], [out], 2)))
        return views, calls

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=shape)
    if kind == 'dtype_view_over_slice':
        fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.int16, device='meta')
    elif kind == 'diagonal_over_slice':
        fake = torch.empty_strided((3,), (9,), dtype=torch.bfloat16, device='meta')
    else:
        fake = torch.empty_strided((4, 8), (0, 1), dtype=torch.int16, device='meta')

    with V.set_graph_handler(graph):
        operand = operands['v']
        unwrap = operand.unwrap_view()
        assert isinstance(unwrap, ir.TensorBox)
        assert isinstance(unwrap.data, ir.BaseView)
        results = []
        for call in calls[:2]:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operand, fake))
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 2
        assert len({result.get_name() for result in results}) == 2
        assert all(result.get_dtype() == fake.dtype for result in results)
        assert all(tuple(result.get_stride()) == fake.stride() for result in results)


@pytest.mark.parametrize('mutable', [False, True])
@pytest.mark.parametrize('kind', ['view_over_strided_slice', 'view_over_permute'])
def test_non_affine_view_chains_do_not_realize_unused_base(mutable, kind):
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        if kind == 'view_over_strided_slice':
            inner = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 1, 0, 8, 2))
            v = fx.call_function(torch.ops.aten.view.default, (inner, [16]))
            views = [
                ('inner', inner, lambda s, _: lowering.slice_(s, 1, 0, 8, 2)),
                ('v', v, lambda _, ops: lowering.view(ops['inner'], [16])),
            ]
        else:
            inner = fx.call_function(torch.ops.aten.permute.default, (prod, [1, 0]))
            v = fx.call_function(torch.ops.aten.view.default, (inner, [32]))
            views = [
                ('inner', inner, lambda s, _: lowering.permute(s, [1, 0])),
                ('v', v, lambda _, ops: lowering.view(ops['inner'], [32])),
            ]
        other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        views.append(('other', other, lambda s, _: lowering.slice_(s, 0, 0, 1)))
        args0 = ([], [v], 0) if mutable else ([v], [out], 0)
        args1 = ([], [v], 1) if mutable else ([v], [out], 1)
        c1 = fx.call_function(torch.ops.flare.storage_call.default, args0)
        c2 = fx.call_function(torch.ops.flare.storage_call.default, args1)
        c3 = fx.call_function(torch.ops.flare.storage_call.default, ([other], [out], 2))
        return views, [c1, c2, c3]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    fake = (
        torch.empty_strided((16,), (1,), dtype=torch.bfloat16, device='meta')
        if kind == 'view_over_strided_slice'
        else torch.empty_strided((32,), (1,), dtype=torch.bfloat16, device='meta')
    )
    with V.set_graph_handler(graph):
        results = []
        for call in calls[:2]:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operands['v'], fake))
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 2
        assert len({result.get_name() for result in results}) == 2
        assert all(tuple(result.get_stride()) == fake.stride() for result in results)


def test_non_affine_view_with_multi_user_base_still_does_not_realize_unused_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        perm = fx.call_function(torch.ops.aten.permute.default, (prod, [1, 0]))
        flat = fx.call_function(torch.ops.aten.view.default, (perm, [32]))
        other = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 1))
        return [
            ('perm', perm, lambda s, _: lowering.permute(s, [1, 0])),
            ('flat', flat, lambda _, ops: lowering.view(ops['perm'], [32])),
            ('other', other, lambda s, _: lowering.slice_(s, 0, 0, 1)),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    fake = torch.empty_strided((32,), (1,), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        results = []
        for call in calls:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operands['flat'], fake))
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 2
        assert len({result.get_name() for result in results}) == 2


def test_mutated_shrinking_view_with_lowered_aliasing_view_realizes_shared_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 1, 3))
        flat = fx.call_function(torch.ops.aten.view.default, (sl, [16]))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([], [sl], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 1))
        return [
            ('sl', sl, lambda s, _: lowering.slice_(s, 0, 1, 3)),
            ('flat', flat, lambda _, ops: lowering.view(ops['sl'], [16])),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx)
    sl_fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    flat_fake = torch.empty_strided((16,), (1,), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['sl'], sl_fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['flat'], flat_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert r1.get_name() == source.get_name()
        assert r2.get_name() == source.get_name()
        assert int(r1.get_layout().offset) == 8
        assert int(r2.get_layout().offset) == 8


def test_cpu_compile_paired_slice_storage_calls_share_compact_buffer():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.data_ptr(), src.untyped_storage().nbytes(), tuple(src.shape),
                     tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out1, out2):
        s = x + 1.0
        v = s[-1:, :]
        torch.ops.flare.storage_call([v], [out1], 0)
        torch.ops.flare.storage_call([v], [out2], 1)
        return out1, out2

    x = torch.randn(512, 8, dtype=torch.bfloat16)
    o1 = torch.empty(1, 8, dtype=torch.bfloat16)
    o2 = torch.empty(1, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = (x + 1.0)[-1:, :]
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]
    assert seen[0][1] == 8 * x.element_size()
    assert seen[0][2:] == ((1, 8), (8, 1), 0)
    torch.testing.assert_close(r1, expected)
    torch.testing.assert_close(r2, expected)


def test_cpu_compile_sibling_slices_share_single_realized_base():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.data_ptr(),
                     tuple(src.shape), tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out1, out2):
        s = x + 1.0
        torch.ops.flare.storage_call([s[:1]], [out1], 0)
        torch.ops.flare.storage_call([s[1:3]], [out2], 1)
        return out1, out2

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    o1 = torch.empty(1, 8, dtype=torch.bfloat16)
    o2 = torch.empty(2, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = x + 1.0
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]
    assert seen[0][4] == 0
    assert seen[1][4] == 8
    assert seen[1][1] - seen[0][1] == 8 * x.element_size()
    torch.testing.assert_close(r1, expected[:1])
    torch.testing.assert_close(r2, expected[1:3])


def test_cpu_compile_chunk_sibling_slices_share_single_realized_base():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out1, out2):
        first, second = (x + 1.0).chunk(2)
        torch.ops.flare.storage_call([first], [out1], 0)
        torch.ops.flare.storage_call([second], [out2], 1)
        return out1, out2

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    o1 = torch.empty(2, 8, dtype=torch.bfloat16)
    o2 = torch.empty(2, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = x + 1.0
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]
    assert seen[0][1] == 0
    assert seen[1][1] == 16
    torch.testing.assert_close(r1, expected[:2])
    torch.testing.assert_close(r2, expected[2:])


def test_cpu_compile_single_small_slice_does_not_allocate_full_base():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().nbytes(), tuple(src.shape),
                     tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out):
        s = x + 1.0
        torch.ops.flare.storage_call([s[-1:, :]], [out], 0)
        return out

    x = torch.randn(512, 8, dtype=torch.bfloat16)
    out = torch.empty(1, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record)])
    try:
        result = compiled(x, out)
    finally:
        compilation._INVOCATIONS.reset(token)

    assert len(seen) == 1
    assert seen[0] == (8 * x.element_size(), (1, 8), (8, 1), 0)
    torch.testing.assert_close(result, (x + 1.0)[-1:, :])


def test_cpu_compile_direct_dtype_view_shares_single_buffer():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.data_ptr(), src.dtype, tuple(src.shape), tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out1, out2):
        v = (x + 1.0).view(torch.int16)
        torch.ops.flare.storage_call([v], [out1], 0)
        torch.ops.flare.storage_call([v], [out2], 1)
        return out1, out2

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    o1 = torch.empty(4, 8, dtype=torch.int16)
    o2 = torch.empty(4, 8, dtype=torch.int16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = (x + 1.0).view(torch.int16)
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]
    assert seen[0][1:] == (torch.int16, (4, 8), (8, 1), 0)
    assert torch.equal(r1, expected)
    assert torch.equal(r2, expected)


def test_cpu_compile_slice_over_dtype_view_siblings_share_single_base():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.dtype, src.storage_offset()))
        dst.copy_(src)

    def forward(x, out1, out2):
        dv = (x + 1.0).view(torch.int16)
        torch.ops.flare.storage_call([dv[:1]], [out1], 0)
        torch.ops.flare.storage_call([dv[1:3]], [out2], 1)
        return out1, out2

    x = torch.randn(4, 8, dtype=torch.bfloat16)
    o1 = torch.empty(1, 8, dtype=torch.int16)
    o2 = torch.empty(2, 8, dtype=torch.int16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = (x + 1.0).view(torch.int16)
    assert len(seen) == 2
    assert seen[0][0] == seen[1][0]
    assert seen[0][1:] == (torch.int16, 0)
    assert seen[1][1:] == (torch.int16, 8)
    assert torch.equal(r1, expected[:1])
    assert torch.equal(r2, expected[1:3])


def test_read_first_shrinking_view_with_lowered_aliasing_view_realizes_shared_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 510, 512))
        flat = fx.call_function(torch.ops.aten.view.default, (sl, [16]))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([sl], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 1))
        return [
            ('sl', sl, lambda s, _: lowering.slice_(s, 0, 510, 512)),
            ('flat', flat, lambda _, ops: lowering.view(ops['sl'], [16])),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(512, 8))
    sl_fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    flat_fake = torch.empty_strided((16,), (1,), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['sl'], sl_fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['flat'], flat_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert r1.get_name() == source.get_name()
        assert r2.get_name() == source.get_name()
        assert int(r1.get_layout().offset) == 4080
        assert int(r2.get_layout().offset) == 4080


def test_read_then_mutate_shrinking_view_preserves_aliasing_with_lowered_view():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 510, 512))
        flat = fx.call_function(torch.ops.aten.view.default, (sl, [16]))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([sl], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([], [sl], 1))
        c3 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 2))
        return [
            ('sl', sl, lambda s, _: lowering.slice_(s, 0, 510, 512)),
            ('flat', flat, lambda _, ops: lowering.view(ops['sl'], [16])),
        ], [c1, c2, c3]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(512, 8))
    sl_fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    flat_fake = torch.empty_strided((16,), (1,), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['sl'], sl_fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['sl'], sl_fake)
        graph.current_node = calls[2]
        r3 = lowering.constrain_to_fake_tensor(operands['flat'], flat_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert {r1.get_name(), r2.get_name(), r3.get_name()} == {source.get_name()}
        assert int(r1.get_layout().offset) == 4080
        assert int(r2.get_layout().offset) == 4080
        assert int(r3.get_layout().offset) == 4080


@pytest.mark.parametrize('hop_kind', ['alias', 'alias_gc', 'same_shape_view'])
def test_mutated_shrinking_view_across_identity_alias_hop_realizes_shared_base(hop_kind):
    runtime_patches.apply()
    hop_fx = {}

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 510, 512))
        if hop_kind == 'same_shape_view':
            hop = fx.call_function(torch.ops.aten.view.default, (sl, [2, 8]))
            hop_entry = ('hop', hop, lambda _, ops: lowering.view(ops['sl'], [2, 8]))
        else:
            hop = fx.call_function(torch.ops.aten.alias.default, (sl,))
            hop_entry = ('hop', hop, lambda _, ops: lowering.lowerings[torch.ops.aten.alias.default](ops['sl']))
        hop_fx['node'] = hop
        flat = fx.call_function(torch.ops.aten.view.default, (hop, [16]))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([], [sl], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([flat], [out], 1))
        return [
            ('sl', sl, lambda s, _: lowering.slice_(s, 0, 510, 512)),
            hop_entry,
            ('flat', flat, lambda _, ops: lowering.view(ops['hop'], [16])),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(512, 8))
    if hop_kind == 'alias_gc':
        del graph.env[hop_fx['node']]
    sl_fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    flat_fake = torch.empty_strided((16,), (1,), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['sl'], sl_fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['flat'], flat_fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert r1.get_name() == source.get_name()
        assert r2.get_name() == source.get_name()
        assert int(r1.get_layout().offset) == 4080
        assert int(r2.get_layout().offset) == 4080


@pytest.mark.parametrize('position', ['before', 'after'])
@pytest.mark.parametrize('level', ['base', 'intermediate'])
def test_non_aliasing_co_consumer_keeps_small_slice_compact(position, level):
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        if level == 'intermediate':
            mid = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 2048, 4096))
            co_target = mid
            last = fx.call_function(torch.ops.aten.slice.Tensor, (mid, 0, 2047, 2048))
            views = [
                ('mid', mid, lambda s, _: lowering.slice_(s, 0, 2048, 4096)),
                ('last', last, lambda _, ops: lowering.slice_(ops['mid'], 0, 2047, 2048)),
            ]
        else:
            co_target = prod
            last = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 4095, 4096))
            views = [('last', last, lambda s, _: lowering.slice_(s, 0, 4095, 4096))]
        if position == 'before':
            fx.call_function(torch.ops.aten.mul.Tensor, (co_target, 2.0))
            call = fx.call_function(torch.ops.flare.storage_call.default, ([last], [out], 0))
        else:
            call = fx.call_function(torch.ops.flare.storage_call.default, ([last], [out], 0))
            fx.call_function(torch.ops.aten.mul.Tensor, (co_target, 2.0))
        return views, [call]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(4096, 8))
    fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        result = lowering.constrain_to_fake_tensor(operands['last'], fake)
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == [1, 8]
        assert tuple(result.get_stride()) == (8, 1)


def test_paired_small_slice_with_non_aliasing_co_consumer_shares_compact_buffer():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        fx.call_function(torch.ops.aten.mul.Tensor, (prod, 2.0))
        last = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 4095, 4096))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([last], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([last], [out], 1))
        return [('last', last, lambda s, _: lowering.slice_(s, 0, 4095, 4096))], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(4096, 8))
    fake = torch.empty_strided((1, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['last'], fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['last'], fake)
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == [1, 8]
        assert r1.get_name() == r2.get_name()


@pytest.mark.parametrize('read_first', [False, True])
def test_mutated_shrinking_view_with_downstream_base_consumer_realizes_base(read_first):
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        sl = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 510, 512))
        calls = []
        if read_first:
            calls.append(fx.call_function(torch.ops.flare.storage_call.default, ([sl], [out], 0)))
        calls.append(fx.call_function(torch.ops.flare.storage_call.default, ([], [sl], len(calls))))
        fx.call_function(torch.ops.aten.mean.default, (prod,))
        return [('sl', sl, lambda s, _: lowering.slice_(s, 0, 510, 512))], calls

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(512, 8))
    sl_fake = torch.empty_strided((2, 8), (8, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        results = []
        for call in calls:
            graph.current_node = call
            results.append(lowering.constrain_to_fake_tensor(operands['sl'], sl_fake))
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert {r.get_name() for r in results} == {source.get_name()}
        assert all(int(r.get_layout().offset) == 4080 for r in results)


def test_channels_last_4d_sibling_slices_share_single_channels_last_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        prod.meta['val'] = torch.empty((2, 3, 4, 5), dtype=torch.bfloat16, device='meta').to(
            memory_format=torch.channels_last
        )
        first = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        second = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 1, 2))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([first], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([second], [out], 1))
        return [
            ('first', first, lambda s, _: lowering.slice_(s, 0, 0, 1)),
            ('second', second, lambda s, _: lowering.slice_(s, 0, 1, 2)),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(2, 3, 4, 5))
    fake = torch.empty_strided((1, 3, 4, 5), (60, 1, 15, 3), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['first'], fake)
        graph.current_node = calls[1]
        r2 = lowering.constrain_to_fake_tensor(operands['second'], fake)
        assert isinstance(source.data.data, ir.ComputedBuffer)
        assert len(graph.buffers) == 1
        assert r1.get_name() == source.get_name()
        assert r2.get_name() == source.get_name()
        assert tuple(r1.get_stride()) == (60, 1, 15, 3)
        assert tuple(r2.get_stride()) == (60, 1, 15, 3)
        assert int(r1.get_layout().offset) == 0
        assert int(r2.get_layout().offset) == 60


def test_channels_last_4d_view_requiring_nchw_strides_does_not_realize_unused_base():
    runtime_patches.apply()

    def build_fx(fx, prod, out):
        prod.meta['val'] = torch.empty((2, 3, 4, 5), dtype=torch.bfloat16, device='meta').to(
            memory_format=torch.channels_last
        )
        first = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 0, 1))
        second = fx.call_function(torch.ops.aten.slice.Tensor, (prod, 0, 1, 2))
        c1 = fx.call_function(torch.ops.flare.storage_call.default, ([first], [out], 0))
        c2 = fx.call_function(torch.ops.flare.storage_call.default, ([second], [out], 1))
        return [
            ('first', first, lambda s, _: lowering.slice_(s, 0, 0, 1)),
            ('second', second, lambda s, _: lowering.slice_(s, 0, 1, 2)),
        ], [c1, c2]

    graph, source, operands, calls = _wire_fx_graph(build_fx, shape=(2, 3, 4, 5))
    nchw_fake = torch.empty_strided((1, 3, 4, 5), (60, 20, 5, 1), dtype=torch.bfloat16, device='meta')
    with V.set_graph_handler(graph):
        graph.current_node = calls[0]
        r1 = lowering.constrain_to_fake_tensor(operands['first'], nchw_fake)
        assert isinstance(source.data.data, ir.Pointwise)
        assert len(graph.buffers) == 1
        assert list(graph.buffers[0].get_size()) == [1, 3, 4, 5]
        assert tuple(r1.get_stride()) == (60, 20, 5, 1)


def test_cpu_compile_read_first_view_and_lowered_alias_share_single_buffer():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record_pair(a, b, dst):
        seen.append((
            (a.untyped_storage().data_ptr(), a.data_ptr(), a.storage_offset()),
            (b.untyped_storage().data_ptr(), b.data_ptr(), b.storage_offset()),
        ))
        dst.copy_(a)

    def forward(x, out):
        s = x + 1.0
        v = s[-2:, :]
        flat = v.view(16)
        torch.ops.flare.storage_call([v, flat], [out], 0)
        return out

    x = torch.randn(512, 8, dtype=torch.bfloat16)
    out = torch.empty(2, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_two_read_invocation(record_pair)])
    try:
        result = compiled(x, out)
    finally:
        compilation._INVOCATIONS.reset(token)

    assert len(seen) == 1
    assert seen[0][0] == seen[0][1]
    assert seen[0][0][2] == 4080
    torch.testing.assert_close(result, (x + 1.0)[-2:, :])


def test_cpu_compile_read_only_separate_calls_for_view_and_lowered_alias_share_buffer():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.data_ptr(), src.storage_offset()))
        dst.copy_(src)

    def forward(x, o1, o2):
        s = x + 1.0
        v = s[-2:, :]
        flat = v.view(16)
        y = flat + 2.0
        torch.ops.flare.storage_call([v], [o1], 0)
        torch.ops.flare.storage_call([flat], [o2], 1)
        return y, o1, o2

    x = torch.randn(512, 8, dtype=torch.bfloat16)
    o1 = torch.empty(2, 8, dtype=torch.bfloat16)
    o2 = torch.empty(16, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record), _invocation(record)])
    try:
        y, r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = (x + 1.0)[-2:, :]
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert seen[0][2] == 4080
    torch.testing.assert_close(y, expected.reshape(16) + 2.0)
    torch.testing.assert_close(r1, expected)
    torch.testing.assert_close(r2, expected.reshape(16))


def test_cpu_compile_mutated_view_across_same_shape_alias_hop_preserves_visibility():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def mutate_add(dst):
        seen.append((dst.untyped_storage().data_ptr(), dst.data_ptr(), dst.storage_offset()))
        dst.add_(10.0)

    def record_read(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.data_ptr(), src.storage_offset()))
        dst.copy_(src)

    def forward(x, o2):
        s = x + 1.0
        v = s[-2:, :]
        v2 = v.view(2, 8)
        flat = v2.view(16)
        y = flat + 2.0
        torch.ops.flare.storage_call([], [v], 0)
        torch.ops.flare.storage_call([flat], [o2], 1)
        return y, o2

    x = torch.zeros(512, 8, dtype=torch.bfloat16)
    o2 = torch.empty(16, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_mutating_invocation(mutate_add), _invocation(record_read)])
    try:
        y, r2 = compiled(x, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    assert len(seen) == 2
    assert seen[0] == seen[1]
    torch.testing.assert_close(y, torch.full((16,), 3.0, dtype=torch.bfloat16))
    torch.testing.assert_close(r2, torch.full((16,), 11.0, dtype=torch.bfloat16))


def test_cpu_compile_read_then_mutate_view_and_lowered_alias_preserves_visibility():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record_read(src, dst):
        seen.append((src.untyped_storage().data_ptr(), src.data_ptr(), src.storage_offset()))
        dst.copy_(src)

    def mutate_add(dst):
        seen.append((dst.untyped_storage().data_ptr(), dst.data_ptr(), dst.storage_offset()))
        dst.add_(10.0)

    def forward(x, o1, o2):
        s = x + 1.0
        v = s[-2:, :]
        flat = v.view(16)
        y = flat + 2.0
        torch.ops.flare.storage_call([v], [o1], 0)
        torch.ops.flare.storage_call([], [v], 1)
        torch.ops.flare.storage_call([flat], [o2], 2)
        return y, o1, o2

    x = torch.zeros(512, 8, dtype=torch.bfloat16)
    o1 = torch.empty(2, 8, dtype=torch.bfloat16)
    o2 = torch.empty(16, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([
        _invocation(record_read),
        _mutating_invocation(mutate_add),
        _invocation(record_read),
    ])
    try:
        y, r1, r2 = compiled(x, o1, o2)
    finally:
        compilation._INVOCATIONS.reset(token)

    assert len(seen) == 3
    assert len({entry[0] for entry in seen}) == 1
    assert len({entry[1] for entry in seen}) == 1
    torch.testing.assert_close(y, torch.full((16,), 3.0, dtype=torch.bfloat16))
    torch.testing.assert_close(r1, torch.full((2, 8), 1.0, dtype=torch.bfloat16))
    torch.testing.assert_close(r2, torch.full((16,), 11.0, dtype=torch.bfloat16))


def test_cpu_compile_non_aliasing_co_consumer_keeps_small_slice_compact():
    runtime_patches.apply()
    torch._dynamo.reset()
    seen = []

    def record(src, dst):
        seen.append((src.untyped_storage().nbytes(), tuple(src.shape),
                     tuple(src.stride()), src.storage_offset()))
        dst.copy_(src)

    def forward(x, out):
        s = x + 1.0
        y = s * 2.0
        torch.ops.flare.storage_call([s[-1:, :]], [out], 0)
        return y, out

    x = torch.randn(512, 8, dtype=torch.bfloat16)
    out = torch.empty(1, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(record)])
    try:
        y, result = compiled(x, out)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected = x + 1.0
    assert len(seen) == 1
    assert seen[0] == (8 * x.element_size(), (1, 8), (8, 1), 0)
    torch.testing.assert_close(y, expected * 2.0)
    torch.testing.assert_close(result, expected[-1:, :])


def test_cpu_compile_mutated_small_slice_with_downstream_base_reduction_sees_mutation():
    runtime_patches.apply()
    torch._dynamo.reset()

    def copy_out(src, dst):
        dst.copy_(src)

    def mutate_add(dst):
        dst.add_(10.0)

    def forward(x, o1):
        s = x + 1.0
        v = s[-2:, :]
        torch.ops.flare.storage_call([v], [o1], 0)
        torch.ops.flare.storage_call([], [v], 1)
        return o1, s.mean()

    x = torch.zeros(512, 8, dtype=torch.bfloat16)
    o1 = torch.empty(2, 8, dtype=torch.bfloat16)
    compiled = torch.compile(forward, backend='inductor', options={'compile_threads': 1})
    token = compilation._INVOCATIONS.set([_invocation(copy_out), _mutating_invocation(mutate_add)])
    try:
        r1, mean = compiled(x, o1)
    finally:
        compilation._INVOCATIONS.reset(token)

    expected_base = torch.ones(512, 8, dtype=torch.bfloat16)
    expected_base[-2:, :] += 10.0
    torch.testing.assert_close(r1, torch.full((2, 8), 1.0, dtype=torch.bfloat16))
    torch.testing.assert_close(mean, expected_base.mean())
