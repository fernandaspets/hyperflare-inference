# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Reuse computed opaque operands before enforcing their exact layouts."""

import operator

from . import _replace


def _count_occurrences(structure, target):
    import torch

    count = 0

    def visit(node):
        nonlocal count
        if node is target:
            count += 1
        return node

    torch.fx.node.map_arg(structure, visit)
    return count


def _fx_arg_value(node, index, name):
    if index < len(node.args):
        return node.args[index]
    return node.kwargs.get(name)


def _is_storage_call_node(node):
    import torch

    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.name() == "flare::storage_call"
    )


def _fx_user_aliases_arg(user, fx_node):
    import torch

    if user.target is operator.getitem:
        return _count_occurrences(user.args[:1], fx_node) > 0
    if isinstance(user.target, torch._ops.OpOverload):
        if user.target in (
            torch.ops.aten._unsafe_view.default,
            torch.ops.aten.lift.default,
            torch.ops.aten.broadcast_tensors.default,
        ):
            return _count_occurrences(user.args[:1], fx_node) > 0
        schema = user.target._schema
        if not any(ret.alias_info is not None for ret in schema.returns):
            return False
        return any(
            arg.alias_info is not None
            and _count_occurrences(_fx_arg_value(user, idx, arg.name), fx_node) > 0
            for idx, arg in enumerate(schema.arguments)
        )
    return False


def _fx_user_mutates_arg(user, fx_node):
    import torch

    if user.target is torch.ops.higher_order.triton_kernel_wrapper_mutation:
        return _count_occurrences((user.args, user.kwargs), fx_node) > 0
    if not isinstance(user.target, torch._ops.OpOverload):
        return False
    schema = user.target._schema
    if not schema.is_mutable:
        return False
    return any(
        arg.alias_info is not None
        and arg.alias_info.is_write
        and _count_occurrences(_fx_arg_value(user, idx, arg.name), fx_node) > 0
        for idx, arg in enumerate(schema.arguments)
    )


def _aliasing_parents(node):
    import torch

    parents = []

    def visit(item):
        if isinstance(item, torch.fx.Node) and _fx_user_aliases_arg(node, item):
            parents.append(item)
        return item

    torch.fx.node.map_arg((node.args, node.kwargs), visit)
    return parents


def _is_before(node, current_node):
    return node.graph is current_node.graph and node < current_node


def _can_alias_via_reinterpret_view(arg, target, exact_strides):
    """Check symbolically whether realizing target lets require_strides alias arg cleanly."""
    import torch
    from torch._inductor import dependencies, ir
    from torch._inductor.utils import sympy_dot
    from torch._inductor.virtualized import V

    device = target.get_device()
    if device is None:
        return False
    base_size = target.get_size()
    base_layout = ir.FlexibleLayout(
        device=device,
        dtype=target.get_dtype(),
        size=base_size,
        is_pinned=False,
    )
    origin = target.data.get_origin_node()
    # Mirror ExternKernel.convert_to_reinterpret_view's layout freeze rule without realizing target.
    if (
        origin is not None
        and "val" in origin.meta
        and (
            ir.is_contiguous_for_memory_format_or_false(
                origin.meta["val"], memory_format=torch.channels_last
            )
            or ir.is_contiguous_for_memory_format_or_false(
                origin.meta["val"], memory_format=torch.channels_last_3d
            )
        )
    ):
        fixed_base = base_layout.as_same_order(ir.make_channels_last_strides_for(base_size))
    else:
        fixed_base = base_layout.as_fixed()

    try:
        index_args, var_ranges = dependencies.index_vars_squeeze(arg.get_size(), prefix="r")
        range_vars = index_args[0]
        reindexed = range_vars
        view = arg.data
        while isinstance(view, ir.BaseView):
            if isinstance(view, ir.ReinterpretView):
                return False
            reindexed = view.make_reindexer()(reindexed)
            view = view.data
        index = fixed_base.make_indexer()(reindexed)
        index = V.graph.sizevars.simplify_with_ranges(index, var_ranges)
        strides = V.graph.sizevars.stride_vars(index, range_vars)
        offset = V.graph.sizevars.offset_var(index, range_vars)
    except NotImplementedError:
        return False

    if index != sympy_dot(range_vars, strides) + offset:
        return False
    if len(strides) != len(exact_strides):
        return False
    return ir.significant_strides_equal(exact_strides, strides, arg.get_size())


def _shrinking_view_reuse(arg, target, current_node):
    """Classify reuse for a shrinking view: 'base' (shared base), 'view' (compact leaf), or 'single'."""
    import torch
    from torch._inductor.virtualized import V

    origin = target.data.get_origin_node()
    env = getattr(V.graph, "env", None)
    if origin is None or not env:
        return "single"

    # Identify FX operand node(s) mapped to arg at current_node.
    leaf_nodes = []

    def collect_leaf(item):
        if isinstance(item, torch.fx.Node) and env.get(item) is arg and item not in leaf_nodes:
            leaf_nodes.append(item)
        return item

    torch.fx.node.map_arg((current_node.args, current_node.kwargs), collect_leaf)

    # Walk origin's alias DAG once to locate every live FX node sharing arg's TensorBox.
    same_box = set()
    origin_aliases = {origin}
    alias_work = [origin]
    while alias_work:
        n = alias_work.pop()
        if env.get(n) is arg:
            same_box.add(n)
        for user in n.users:
            if _fx_user_aliases_arg(user, n) and user not in origin_aliases:
                origin_aliases.add(user)
                alias_work.append(user)

    if not leaf_nodes:
        leaf_nodes = list(same_box)
    if not leaf_nodes:
        return "single"

    # Trace all aliasing ancestors from leaf_nodes back to origin.
    ancestors = set(leaf_nodes)
    anc_work = list(leaf_nodes)
    while anc_work:
        n = anc_work.pop()
        if n is origin:
            continue
        for parent in _aliasing_parents(n):
            if parent not in ancestors:
                ancestors.add(parent)
                anc_work.append(parent)
    if origin not in ancestors:
        return "single"

    # Inspect the aliasing subtree rooted at same_box for:
    # - live already-lowered distinct views (replacing arg.data would detach them),
    # - storage-offset-sensitive ops such as as_strided,
    # - current or future mutations on arg or any transitive alias,
    # - remaining live uses of same_box.
    leaf_mutated = False
    live_leaf_uses = 0
    seen_desc = set(same_box)
    desc_work = list(same_box)
    while desc_work:
        n = desc_work.pop()
        in_same_box = n in same_box
        for user in n.users:
            if _fx_user_mutates_arg(user, n) and not _is_before(user, current_node):
                leaf_mutated = True
            if _fx_user_aliases_arg(user, n):
                if (
                    isinstance(user.target, torch._ops.OpOverload)
                    and user.target.name().startswith("aten::as_strided")
                    and (user in env or not _is_before(user, current_node))
                ):
                    return "base"
                if user in env:
                    if env[user] is not arg:
                        return "base"
                elif _is_before(user, current_node):
                    # Already lowered and evicted from env; continue in case a lowered child is still live.
                    if user not in seen_desc:
                        seen_desc.add(user)
                        desc_work.append(user)
                else:
                    if in_same_box:
                        live_leaf_uses += _count_occurrences((user.args, user.kwargs), n)
                    if user not in seen_desc:
                        seen_desc.add(user)
                        desc_work.append(user)
            elif in_same_box and not _is_before(user, current_node):
                live_leaf_uses += _count_occurrences((user.args, user.kwargs), n)

    # Check strict ancestors for sibling consumers that share the realized base or
    # would observe a mutation on arg (or a transitive alias).
    strict_ancestors = ancestors - same_box
    for anc in strict_ancestors:
        for user in anc.users:
            if user in ancestors or user in same_box:
                continue
            if not _is_before(user, current_node):
                if _is_storage_call_node(user):
                    return "base"
                if user.op == "output" and anc is origin:
                    return "base"
                if leaf_mutated or _fx_user_mutates_arg(user, anc):
                    return "base"
            if _fx_user_aliases_arg(user, anc):
                sib_seen = {user}
                sib_work = [user]
                while sib_work:
                    b = sib_work.pop()
                    for bu in b.users:
                        if not _is_before(bu, current_node):
                            if _is_storage_call_node(bu):
                                return "base"
                            if leaf_mutated or _fx_user_mutates_arg(bu, b):
                                return "base"
                        if _fx_user_aliases_arg(bu, b) and bu not in same_box and bu not in sib_seen:
                            sib_seen.add(bu)
                            sib_work.append(bu)

    if live_leaf_uses > 1 or leaf_mutated:
        return "view"
    return "single"


def _constrain_storage_call_view(arg, fake_arg, node):
    import torch
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    cache_compact_view = False
    # Match ExternKernel.require_strides: unwrap_view() stops at any nested TensorBox,
    # so only StorageBox(Pointwise) or a single TensorBox(StorageBox(Pointwise)) can alias.
    unwrap = arg.unwrap_view()
    target = unwrap.data if isinstance(unwrap, ir.TensorBox) else unwrap
    if isinstance(target, ir.StorageBox) and isinstance(target.data, ir.Pointwise):
        exact_strides = [
            s.node.expr if isinstance(s, torch.SymInt) else s
            for s in fake_arg.stride()
        ]
        if _can_alias_via_reinterpret_view(arg, target, exact_strides):
            base_bytes = target.get_numel() * target.get_dtype().itemsize
            view_bytes = arg.get_numel() * arg.get_dtype().itemsize
            if V.graph.sizevars.statically_known_leq(base_bytes, view_bytes):
                target.realize()
            else:
                reuse = _shrinking_view_reuse(arg, target, node)
                if reuse == "base":
                    target.realize()
                elif reuse == "view":
                    cache_compact_view = True

    result = ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())
    if (
        cache_compact_view
        and isinstance(result, ir.TensorBox)
        and isinstance(result.data, ir.StorageBox)
        and isinstance(result.data.data, ir.ComputedBuffer)
    ):
        # Cache the compact StorageBox on arg so repeated consumers share it without
        # computing or allocating unused base elements.
        arg.data = result.data
        return arg
    return result


def replacements():
    from torch._inductor import lowering

    constrain = _replace(lowering.constrain_to_fake_tensor, ((
        (
            "    if isinstance(arg, ir.IRNode):\n"
            "        return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())\n"
        ),
        (
            "    if isinstance(arg, ir.IRNode):\n"
            "        if isinstance(arg, ir.TensorBox):\n"
            "            node = V.graph.current_node\n"
            "            if (node is not None and isinstance(node.target, torch._ops.OpOverload)\n"
            "                    and node.target.name() == 'flare::storage_call'):\n"
            "                if isinstance(arg.data, ir.StorageBox) and isinstance(arg.data.data, ir.Pointwise):\n"
            "                    arg.realize()\n"
            "                elif isinstance(arg.data, ir.BaseView) and not isinstance(arg.data, ir.ReinterpretView):\n"
            "                    from ignition.runtime_patches.operator_layouts import _constrain_storage_call_view\n"
            "                    return _constrain_storage_call_view(arg, fake_arg, node)\n"
            "        return ir.ExternKernel.require_exact_strides(arg, fake_arg.stride())\n"
        ),
    ),), allow_applied=True)
    return [(lowering, 'constrain_to_fake_tensor', constrain)]
