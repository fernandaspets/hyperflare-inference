# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from ignition.direct.packing import pack
from ignition.direct.scheduler import Lane, Layout, Request, SamplingParameters, Step
from ignition.preparation import contract as c, runtime_core_pb2 as p


@pytest.mark.parametrize("indexing,rows", [
    (p.ACTIVE_ROW, [0, 1]), (p.REQUEST_ROW, [3, 1]), (p.SUBMISSION_ROW, [0, 1]),
])
def test_dense_semantics_preserve_offsets_and_inactive_rows(indexing, rows):
    bindings = [c.binding("counts", p.PROMPT_HISTOGRAM, indexing, offset=-2, padding=19),
                c.binding("mask", p.GRAMMAR_MASK, indexing, offset=5, padding=27)]
    layout = Layout(capacity=4, max_active=4, context=512, page_tokens=128, table_width=4,
                    pages=16, snapshots=0, prefill_chunk=128, vocabulary=35, eos=(1,),
                    graphs={("init", 2, 1): "init2"}, bindings={"init2": bindings},
                    buffer_specs={"counts": (np.dtype("int32"), (4, 35)),
                                  "mask": (np.dtype("int64"), (4, 2))}, page_views={})
    prompts = [[34, 0, 34], [1] * 256 + [33]]
    lanes = []
    for slot, prompt in zip((3, 1), prompts):
        request = Request(slot, prompt, 1, SamplingParameters())
        request.slot = slot
        lanes.append(Lane(request, 0, 1))
    uploads = pack(layout, Step("init", "init2", 2, 1, lanes, 1))
    expected = []
    for name, padding in (("counts", 19), ("mask", 27)):
        dtype, (_, width) = layout.buffer_specs[name]
        data = np.full((4, width), padding, dtype=dtype)
        for row, prompt in zip(rows, prompts):
            data[row] = [prompt.count(i) - 2 for i in range(width)] if name == "counts" else 4
            if indexing != p.SUBMISSION_ROW:
                expected.append((name, row * width * dtype.itemsize, data[row].tobytes()))
        if indexing == p.SUBMISSION_ROW:
            expected.append((name, 0, data.tobytes()))
    assert uploads == expected
    assert [lane.request.prompt for lane in lanes] == prompts
