/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{collections::hash_map::RandomState, hash::BuildHasher, sync::OnceLock};

use super::super::metrics::scheduler::{
    Dispatch, GraphLabel, GraphSample, RequestDetail, SchedulerDetail, SchedulerMetrics,
    TRACE_CAPACITY,
};
use super::*;
use crate::{
    execution::GraphKind,
    scheduler::{RequestHandle, RequestPhase},
};

const INTERVAL_NS: u64 = 2_000_000_000;
const HISTORY_NS: u64 = 10_000_000_000;
const HISTORY_CAPACITY: usize = 16_384;
const REQUEST_ROWS: usize = 128;
const REQUEST_SEEN_CAP: usize = 256;
const FAST_SLOT_CAP: usize = 512;
/// Maximum `rows * width` cells buffered per `activity_bins` pass inside `render_requests`,
/// keeping temporary allocation bounded on oversized terminals while preserving a single pass
/// for normal terminal sizes (`<= 16,384` cells).
const ACTIVITY_BIN_CELL_CAP: usize = 16_384;
const BAR_MAX_WIDTH: usize = 24;
const BAR_FILLED: &str = "████████████████████████";
const BAR_EMPTY: &str = "░░░░░░░░░░░░░░░░░░░░░░░░";

const _: () = assert!(REQUEST_SEEN_CAP >= REQUEST_ROWS * 2 && REQUEST_SEEN_CAP.is_power_of_two());
const _: () = assert!(BAR_FILLED.len() == BAR_MAX_WIDTH * '█'.len_utf8());
const _: () = assert!(BAR_EMPTY.len() == BAR_MAX_WIDTH * '░'.len_utf8());

fn request_seen_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x5245_5155_4553_5453u64))
}

/// Stack-backed O(1) deduplication set for `SchedulerView::requests` (bounded to
/// `<= REQUEST_ROWS` insertions, load factor `<= 0.5`), paired with a per-slot
/// last-seen generation cache that skips hashing/probing on steady-state runs.
struct RequestSeenSet {
    keys: [RequestHandle; REQUEST_SEEN_CAP],
    occupied: [u64; REQUEST_SEEN_CAP / 64],
    fast_slot_gen: [u64; FAST_SLOT_CAP],
    seed: u64,
}

impl RequestSeenSet {
    #[inline]
    fn new() -> Self {
        Self {
            keys: [RequestHandle {
                slot: 0,
                generation: 0,
            }; REQUEST_SEEN_CAP],
            occupied: [0; REQUEST_SEEN_CAP / 64],
            fast_slot_gen: [0; FAST_SLOT_CAP],
            seed: request_seen_seed(),
        }
    }

    #[inline]
    fn insert(&mut self, handle: RequestHandle) -> bool {
        let slot = handle.slot as usize;
        if handle.generation != 0 && slot < FAST_SLOT_CAP {
            if self.fast_slot_gen[slot] == handle.generation {
                return false;
            }
            self.fast_slot_gen[slot] = handle.generation;
        }
        let mut h = (u64::from(handle.slot).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ handle.generation
            ^ self.seed)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 31;
        let mut idx = (h as usize) & (REQUEST_SEEN_CAP - 1);
        loop {
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if (self.occupied[word] & bit) == 0 {
                self.occupied[word] |= bit;
                self.keys[idx] = handle;
                return true;
            }
            if self.keys[idx] == handle {
                return false;
            }
            idx = (idx + 1) & (REQUEST_SEEN_CAP - 1);
        }
    }
}

#[inline]
fn is_model_work(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::ScoredPrefill
            | GraphKind::Decode
            | GraphKind::Speculative
            | GraphKind::Vision
    )
}

#[inline]
fn activity_column(age: u64, width: usize) -> usize {
    let bucket = if (width as u64) <= u64::MAX / HISTORY_NS {
        (age * width as u64 / HISTORY_NS) as usize
    } else {
        (age as u128 * width as u128 / HISTORY_NS as u128) as usize
    };
    width - 1 - bucket
}

fn push_activity_spans(bins: &[Option<GraphKind>], out: &mut Vec<Span<'static>>) {
    let empty_style = Style::default().fg(Color::Rgb(50, 64, 80));
    for &kind in bins {
        match kind {
            Some(kind) => {
                let (symbol, color) = kind_style(kind);
                out.push(Span::styled(symbol, Style::default().fg(color)));
            }
            None => out.push(Span::styled("·", empty_style)),
        }
    }
}

pub(super) struct SchedulerView {
    now_ns: u64,
    incoming: VecDeque<GraphSample>,
    samples: VecDeque<GraphSample>,
    detail: SchedulerDetail,
    dispatch: Option<Dispatch>,
    truncated_at_ns: Option<u64>,
    offset: usize,
}

impl Default for SchedulerView {
    fn default() -> Self {
        Self {
            now_ns: 0,
            incoming: VecDeque::with_capacity(TRACE_CAPACITY),
            samples: VecDeque::with_capacity(HISTORY_CAPACITY),
            detail: SchedulerDetail::default(),
            dispatch: None,
            truncated_at_ns: None,
            offset: 0,
        }
    }
}

#[derive(Default)]
struct GraphTotal {
    graph: usize,
    calls: usize,
    timed: usize,
    gpu_ns: u64,
    max_ns: u64,
    lanes: usize,
}

impl SchedulerView {
    pub fn sample(&mut self, metrics: &SchedulerMetrics, now_ns: u64) {
        self.now_ns = now_ns;
        (self.detail, self.dispatch) = metrics.drain(&mut self.incoming);
        for sample in self.incoming.drain(..) {
            if self.samples.len() == HISTORY_CAPACITY {
                self.truncated_at_ns = self.samples.pop_front().map(|s| s.at_ns);
            }
            self.samples.push_back(sample);
        }
        while self
            .samples
            .front()
            .is_some_and(|s| now_ns.saturating_sub(s.at_ns) >= HISTORY_NS)
        {
            self.samples.pop_front();
        }
        if self.offset != 0 {
            self.offset = self.offset.min(self.requests().len().saturating_sub(1));
        }
    }

    pub fn scroll(&mut self, delta: isize) {
        let next = self.offset.saturating_add_signed(delta);
        self.offset = if next == 0 {
            0
        } else {
            next.min(self.requests().len().saturating_sub(1))
        };
    }

    fn totals(&self, graphs: usize) -> Vec<GraphTotal> {
        if graphs == 0 {
            return Vec::new();
        }
        let mut totals: Vec<_> = (0..graphs)
            .map(|graph| GraphTotal {
                graph,
                ..Default::default()
            })
            .collect();
        let now_ns = self.now_ns;
        let (front, back) = self.samples.as_slices();
        for sample in front.iter().chain(back.iter()) {
            if now_ns.saturating_sub(sample.at_ns) >= INTERVAL_NS {
                continue;
            }
            let Some(total) = totals.get_mut(sample.graph) else {
                continue;
            };
            total.calls += 1;
            let mut lanes = 0usize;
            for &g in &sample.generations {
                lanes += usize::from(g != 0);
            }
            total.lanes += lanes;
            if let Some(ns) = sample.gpu_ns {
                total.timed += 1;
                total.gpu_ns = total.gpu_ns.saturating_add(ns);
                total.max_ns = total.max_ns.max(ns);
            }
        }
        totals.retain(|t| t.calls > 0);
        totals.sort_by_key(|t| (std::cmp::Reverse(t.gpu_ns), t.graph));
        totals
    }

    fn requests(&self) -> Vec<RequestHandle> {
        let mut rows: Vec<_> = self
            .detail
            .requests
            .iter()
            .flatten()
            .map(|r| r.handle)
            .collect();
        if rows.len() >= REQUEST_ROWS {
            return rows;
        }
        let mut seen = RequestSeenSet::new();
        for &handle in &rows {
            seen.insert(handle);
        }
        let (front, back) = self.samples.as_slices();
        for sample in back.iter().rev().chain(front.iter().rev()) {
            for (slot, &generation) in sample.generations.iter().enumerate() {
                if generation == 0 {
                    continue;
                }
                let handle = RequestHandle {
                    slot: slot as u32,
                    generation,
                };
                if seen.insert(handle) {
                    rows.push(handle);
                    if rows.len() >= REQUEST_ROWS {
                        return rows;
                    }
                }
            }
        }
        rows
    }

    fn request_detail(&self, handle: RequestHandle) -> Option<RequestDetail> {
        self.detail
            .requests
            .get(handle.slot as usize)
            .copied()
            .flatten()
            .filter(|r| r.handle == handle)
    }

    fn activity_bins(
        &self,
        handles: &[RequestHandle],
        width: usize,
        catalog: &[GraphLabel],
    ) -> Vec<Option<GraphKind>> {
        if handles.is_empty() || width == 0 {
            return Vec::new();
        }
        let mut bins = vec![None; handles.len() * width];
        let now_ns = self.now_ns;
        let use_slot_index = handles.len() > 16
            && handles.len() < u16::MAX as usize
            && handles
                .iter()
                .all(|h| h.generation != 0 && (h.slot as usize) < FAST_SLOT_CAP);
        let mut slot_head = [u16::MAX; FAST_SLOT_CAP];
        let mut next_row = Vec::new();
        if use_slot_index {
            next_row.resize(handles.len(), u16::MAX);
            for (row_idx, handle) in handles.iter().enumerate() {
                let slot = handle.slot as usize;
                next_row[row_idx] = slot_head[slot];
                slot_head[slot] = row_idx as u16;
            }
        }

        let (front, back) = self.samples.as_slices();
        for sample in front.iter().chain(back.iter()) {
            let age = now_ns.saturating_sub(sample.at_ns);
            if age >= HISTORY_NS {
                continue;
            }
            let Some(graph) = catalog.get(sample.graph) else {
                continue;
            };
            let kind = graph.kind;
            let column = activity_column(age, width);
            let work = is_model_work(kind);
            if use_slot_index
                && sample.generations.len() < handles.len()
                && sample.generations.len() <= FAST_SLOT_CAP
            {
                for (slot, &generation) in sample.generations.iter().enumerate() {
                    if generation == 0 {
                        continue;
                    }
                    let mut cur = slot_head[slot];
                    while cur != u16::MAX {
                        let row_idx = cur as usize;
                        if handles[row_idx].generation == generation {
                            let cell = &mut bins[row_idx * width + column];
                            if work || !cell.is_some_and(is_model_work) {
                                *cell = Some(kind);
                            }
                        }
                        cur = next_row[row_idx];
                    }
                }
            } else {
                for (row_idx, handle) in handles.iter().enumerate() {
                    if sample
                        .generations
                        .get(handle.slot as usize)
                        .copied()
                        .unwrap_or(0)
                        != handle.generation
                    {
                        continue;
                    }
                    let cell = &mut bins[row_idx * width + column];
                    if work || !cell.is_some_and(is_model_work) {
                        *cell = Some(kind);
                    }
                }
            }
        }
        bins
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn activity(
        &self,
        handle: RequestHandle,
        width: usize,
        catalog: &[GraphLabel],
    ) -> Vec<Span<'static>> {
        let bins = self.activity_bins(&[handle], width, catalog);
        let mut spans = Vec::with_capacity(width);
        push_activity_spans(&bins, &mut spans);
        spans
    }

    pub fn render(
        &self,
        frame: &mut Frame,
        area: Rect,
        snapshot: Snapshot,
        metrics: &SchedulerMetrics,
    ) {
        let catalog = metrics.catalog.get().map_or(&[][..], Vec::as_slice);
        let rows = Layout::vertical([
            Constraint::Length(3),
            Constraint::Percentage(42),
            Constraint::Min(4),
            Constraint::Length(2),
        ])
        .split(area);
        let last = self
            .dispatch
            .and_then(|d| catalog.get(d.graph).map(|g| (d, g)));
        let last_line = last.map_or_else(
            || " Waiting for graph submissions".to_owned(),
            |(d, g)| {
                let estimate = if d.estimate_ns == 0 {
                    "? (learning)".to_owned()
                } else {
                    format!("{:.2} ms", ms(d.estimate_ns))
                };
                format!(
                    " Last: {} · {} requests · estimate {}{} · {:.1}s ago",
                    g.name,
                    d.requests,
                    estimate,
                    if d.feedback { " · feedback" } else { "" },
                    self.now_ns.saturating_sub(d.at_ns) as f64 / 1e9
                )
            },
        );
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(format!(
                    " ACTIVE {}   QUEUED {}   IN FLIGHT {}   state age {:.1}s",
                    snapshot.active,
                    snapshot.pending,
                    self.detail.outstanding,
                    self.now_ns.saturating_sub(self.detail.at_ns) as f64 / 1e9
                )),
                Line::from(last_line).style(Style::default().fg(MUTED)),
                Line::from(self.completion_line(catalog)).style(Style::default().fg(MUTED)),
            ]),
            rows[0],
        );
        self.render_graphs(frame, rows[1], catalog);
        self.render_requests(frame, rows[2], catalog);
        let dropped = metrics.dropped.load(Ordering::Relaxed);
        let truncated = self
            .truncated_at_ns
            .is_some_and(|at| self.now_ns.saturating_sub(at) < HISTORY_NS);
        frame.render_widget(Paragraph::new(vec![
            Line::from(" GPU time: max rank interval. Share is of observed graph time, not utilization."),
            Line::from(format!(" ↑ ↓ requests   P prefill  D decode  S speculative  I/R/U/C/V setup   dropped {dropped}{}",
                if truncated { " · history truncated" } else { "" })),
        ]).style(Style::default().fg(MUTED)), rows[3]);
    }

    fn completion_line(&self, catalog: &[GraphLabel]) -> String {
        use crate::scheduler::{CostFreshness, TimingOrigin};
        let Some(sample) = self.samples.back() else {
            return " Waiting for graph completion timings".to_owned();
        };
        let name = catalog.get(sample.graph).map_or("?", |graph| graph.name.as_str());
        let status = match sample.selection.freshness {
            CostFreshness::Unknown => "unknown",
            CostFreshness::Fresh => "fresh",
            CostFreshness::Stale => "stale",
        };
        let origin = match sample.selection.origin {
            TimingOrigin::Ordinary => "service".to_owned(),
            TimingOrigin::Discovery => "discovery".to_owned(),
            TimingOrigin::Acceptance => sample.selection.refresh_episode
                .map_or_else(|| "acceptance".to_owned(), |id| format!("acceptance #{id}")),
            TimingOrigin::Refresh => sample.selection.refresh_episode
                .map_or_else(|| "refresh".to_owned(), |id| format!("refresh #{id}")),
        };
        let estimate = if sample.selection.retained_ns == 0 {
            "?".to_owned()
        } else {
            format!("{:.2}", ms(sample.selection.retained_ns))
        };
        let gpu = sample.gpu_ns.map_or_else(|| "?".to_owned(), |ns| format!("{:.2}", ms(ns)));
        let age = sample.selection.observed_at_ns.map_or_else(|| "?".to_owned(), |at| {
            format!("{:.1}s", sample.selection.selected_at_ns.saturating_sub(at) as f64 / 1e9)
        });
        format!(
            " Done #{} {name} · {origin}/{status} · est {estimate} GPU {gpu} wall {:.2} ms{} · age {age} · credit {:.2}→{:.2} ms",
            sample.fence.0, ms(sample.wall_ns), if sample.queued { " queued" } else { "" },
            sample.selection.credit_ns / 1e6, sample.credit_after_ns / 1e6,
        )
    }

    fn render_graphs(&self, frame: &mut Frame, area: Rect, catalog: &[GraphLabel]) {
        let totals = self.totals(catalog.len());
        let untimed: usize = totals.iter().map(|t| t.calls - t.timed).sum();
        let block = Block::bordered()
            .border_type(BorderType::Rounded)
            .title(format!(" GRAPH COMPLETIONS · last 2s · {untimed} untimed "))
            .border_style(Style::default().fg(MUTED));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let total_ns: u64 = totals.iter().map(|t| t.gpu_ns).sum();
        let wide = inner.width >= 90;
        let mut lines = vec![
            Line::from(if wide {
                " Graph shape             Calls   Req/call   Mean ms    Max ms   GPU time share"
            } else {
                " Graph shape             Calls  Mean ms   GPU time share"
            })
            .style(Style::default().fg(MUTED)),
        ];
        if totals.is_empty() {
            lines.push(Line::from(" No graph completions in this interval."));
        }
        let available = inner.height.saturating_sub(1) as usize;
        let shown = if totals.len() > available {
            available.saturating_sub(1)
        } else {
            available
        };
        for t in totals.iter().take(shown) {
            let graph = &catalog[t.graph];
            let share = if total_ns == 0 {
                0.0
            } else {
                t.gpu_ns as f64 / total_ns as f64
            };
            let mean = if t.timed == 0 {
                "—".to_owned()
            } else {
                format!("{:.2}", ms(t.gpu_ns) / t.timed as f64)
            };
            let (_, color) = kind_style(graph.kind);
            let label = shape(graph);
            let max = if t.timed == 0 {
                "—".to_owned()
            } else {
                format!("{:.2}", ms(t.max_ns))
            };
            let prefix = if wide {
                format!(
                    " {label:<23} {:>5}  {:>8.2}  {mean:>8}  {max:>8}   ",
                    t.calls,
                    t.lanes as f64 / t.calls as f64,
                )
            } else {
                format!(" {label:<23} {:>5} {mean:>8}   ", t.calls)
            };
            let bar_width = (inner.width as usize)
                .saturating_sub(prefix.chars().count() + 7)
                .min(BAR_MAX_WIDTH);
            let filled = ((share * bar_width as f64).round() as usize).min(bar_width);
            lines.push(Line::from(vec![
                Span::styled(prefix, Style::default().fg(color)),
                Span::styled(
                    &BAR_FILLED[..filled * '█'.len_utf8()],
                    Style::default().fg(color),
                ),
                Span::styled(
                    &BAR_EMPTY[..(bar_width - filled) * '░'.len_utf8()],
                    Style::default().fg(Color::Rgb(50, 64, 80)),
                ),
                Span::raw(if total_ns == 0 {
                    "     —".to_owned()
                } else {
                    format!(" {:>5.1}%", share * 100.0)
                }),
            ]));
        }
        if totals.len() > shown && available > 0 {
            let omitted = &totals[shown..];
            lines.push(
                Line::from(format!(
                    " +{} other shapes · {} calls · {:.2} ms GPU",
                    omitted.len(),
                    omitted.iter().map(|t| t.calls).sum::<usize>(),
                    ms(omitted.iter().map(|t| t.gpu_ns).sum())
                ))
                .style(Style::default().fg(MUTED)),
            );
        }
        frame.render_widget(Paragraph::new(lines), inner);
    }

    fn render_requests(&self, frame: &mut Frame, area: Rect, catalog: &[GraphLabel]) {
        let requests = self.requests();
        let block = Block::bordered()
            .border_type(BorderType::Rounded)
            .title(format!(
                " REQUEST COMPLETIONS · last 10s · {} rows{} ",
                requests.len(),
                if requests.len() >= REQUEST_ROWS {
                    " (limit)"
                } else {
                    ""
                }
            ))
            .border_style(Style::default().fg(MUTED));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let wide = inner.width >= 100;
        let header = if wide {
            format!(
                " {:<14} {:<10} {:>11} {:>6} {:>7} {:>7} {:>7} ",
                "Request", "Phase", "Prompt", "Output", "Gap ms", "Out ms", "Bursts"
            )
        } else {
            format!(" {:<14} {:<10} {:>6} ", "Request", "Phase", "Gap ms")
        };
        let prefix_width = header.chars().count();
        let width = (inner.width as usize).saturating_sub(prefix_width);
        let mut lines = vec![
            Line::from(format!(
                "{header}−10s{}now",
                " ".repeat(width.saturating_sub(7))
            ))
            .style(Style::default().fg(MUTED)),
        ];
        let start = self.offset.min(requests.len());
        let visible_cap = inner.height.saturating_sub(1) as usize;
        let visible = &requests[start..requests.len().min(start.saturating_add(visible_cap))];
        let strip_rows = if width == 0 {
            visible.len().max(1)
        } else {
            (ACTIVITY_BIN_CELL_CAP / width).max(1)
        };
        for chunk in visible.chunks(strip_rows) {
            let activity_bins = if width > 0 {
                self.activity_bins(chunk, width, catalog)
            } else {
                Vec::new()
            };
            for (row_idx, handle) in chunk.iter().enumerate() {
                let label = format!("{}.{}", handle.slot, handle.generation);
                let detail = self.request_detail(*handle);
                let prefix = match detail {
                    Some(r) => {
                        let phase = phase(r.phase);
                        let gap = ms(self.detail.at_ns.saturating_sub(r.last_progress_ns));
                        if wide {
                            let output_gap = r.last_output_ns.map_or_else(
                                || "—".to_owned(),
                                |at| format!("{:.0}", ms(self.detail.at_ns.saturating_sub(at))),
                            );
                            format!(
                                " {label:<14} {phase:<10} {:>11} {:>6} {gap:>7.0} {output_gap:>7} {:>7} ",
                                format!("{}/{}", r.consumed.min(r.prompt as u64), r.prompt),
                                r.generated,
                                r.published_deliveries
                            )
                        } else {
                            format!(" {label:<14} {phase:<10} {gap:>6.0} ")
                        }
                    }
                    None => format!(
                        " {:<width$}",
                        format!("{label:<14} retired"),
                        width = prefix_width.saturating_sub(1)
                    ),
                };
                let mut spans = Vec::with_capacity(1 + width);
                spans.push(Span::styled(
                    prefix,
                    Style::default().fg(if detail.is_some() { TEXT } else { MUTED }),
                ));
                if width > 0 {
                    push_activity_spans(
                        &activity_bins[row_idx * width..(row_idx + 1) * width],
                        &mut spans,
                    );
                }
                lines.push(Line::from(spans));
            }
        }
        if requests.is_empty() {
            lines.push(Line::from(" No active or recently served requests."));
        }
        frame.render_widget(Paragraph::new(lines), inner);
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn shape(graph: &GraphLabel) -> String {
    let name = match graph.kind {
        GraphKind::ScoredPrefill => "scored prefill",
        GraphKind::TerminalPrefill => "terminal prefill",
        GraphKind::Prefill => "prefill",
        GraphKind::Decode => "decode",
        GraphKind::Speculative => "speculative",
        GraphKind::Mixed => "mixed",
        GraphKind::Init => "init",
        GraphKind::Restore => "restore",
        GraphKind::Resume => "resume",
        GraphKind::Snapshot => "snapshot",
        GraphKind::Vision => "vision",
    };
    if graph.kind == GraphKind::Mixed {
        format!(
            "{name} b{} p{} w{}",
            graph.batch, graph.prefill, graph.tokens
        )
    } else if graph.packed != 0 {
        format!("{name} b{} w{} rows{}", graph.batch, graph.tokens, graph.packed)
    } else if graph.kind == GraphKind::Speculative {
        format!(
            "{name} b{} d{}",
            graph.batch,
            graph.tokens.saturating_sub(1)
        )
    } else {
        format!("{name} b{} t{}", graph.batch, graph.tokens)
    }
}

fn kind_style(kind: GraphKind) -> (&'static str, Color) {
    match kind {
        GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::ScoredPrefill => ("P", CYAN),
        GraphKind::Decode => ("D", GREEN),
        GraphKind::Speculative => ("S", PURPLE),
        GraphKind::Mixed => ("M", CYAN),
        GraphKind::Init => ("I", MUTED),
        GraphKind::Restore => ("R", GOLD),
        GraphKind::Resume => ("U", GOLD),
        GraphKind::Snapshot => ("C", MUTED),
        GraphKind::Vision => ("V", GOLD),
    }
}

fn phase(phase: RequestPhase) -> &'static str {
    match phase {
        RequestPhase::Initialize => "init",
        RequestPhase::Inbound => "inbound",
        RequestPhase::Restore => "restore",
        RequestPhase::Vision => "vision",
        RequestPhase::Prefill => "prefill",
        RequestPhase::Resume => "resume",
        RequestPhase::Decode => "decode",
        RequestPhase::Snapshot => "snapshot",
        RequestPhase::Finishing => "finishing",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    fn catalog() -> Vec<GraphLabel> {
        vec![
            GraphLabel {
                name: "prefill_1_1024".into(),
                kind: GraphKind::Prefill,
                batch: 1,
                tokens: 1024,
                prefill: 0,
                packed: 0,
            },
            GraphLabel {
                name: "speculative_4_6".into(),
                kind: GraphKind::Speculative,
                batch: 4,
                tokens: 6,
                prefill: 0,
                packed: 0,
            },
            GraphLabel {
                name: "snapshot_1".into(),
                kind: GraphKind::Snapshot,
                batch: 1,
                tokens: 1,
                prefill: 0,
                packed: 0,
            },
        ]
    }

    fn sample(at_ns: u64, graph: usize, generation: u64, gpu_ns: Option<u64>) -> GraphSample {
        GraphSample {
            at_ns,
            fence: crate::cache::Fence(at_ns),
            graph,
            gpu_ns,
            wall_ns: gpu_ns.unwrap_or(0),
            queued: false,
            selection: Default::default(),
            credit_after_ns: 0.0,
            generations: vec![generation],
        }
    }

    fn fixture() -> (SchedulerView, Metrics, History) {
        let metrics = Metrics::default();
        metrics.scheduler_trace.catalog.set(catalog()).ok().unwrap();
        let mut view = SchedulerView {
            now_ns: 10_000_000_000,
            ..Default::default()
        };
        view.samples.extend([
            sample(8_000_000_000, 0, 1, Some(99_000_000)),
            sample(9_000_000_000, 0, 1, Some(20_000_000)),
            sample(9_500_000_000, 1, 2, Some(5_000_000)),
            sample(9_600_000_000, 1, 2, Some(5_000_000)),
            sample(9_700_000_000, 1, 2, None),
            sample(9_800_000_000, 2, 2, Some(1_000_000)),
        ]);
        view.detail.at_ns = view.now_ns;
        view.detail.requests.push(Some(RequestDetail {
            handle: RequestHandle {
                slot: 0,
                generation: 2,
            },
            phase: RequestPhase::Decode,
            consumed: 1027,
            prompt: 1024,
            generated: 3,
            last_progress_ns: 9_990_000_000,
            last_output_ns: Some(9_985_000_000),
            published_deliveries: 2,
        }));
        view.dispatch = Some(Dispatch {
            at_ns: view.now_ns,
            graph: 1,
            requests: 1,
            estimate_ns: 0,
            feedback: true,
        });
        let history = History::new(
            Instant::now(),
            Snapshot {
                active: 1,
                ..Default::default()
            },
        );
        (view, metrics, history)
    }

    #[test]
    fn intervals_weight_measured_time_and_request_reuse_keeps_separate_histories() {
        let (mut view, _, _) = fixture();
        let totals = view.totals(3);
        assert_eq!(
            totals.iter().map(|t| t.gpu_ns).collect::<Vec<_>>(),
            vec![20_000_000, 10_000_000, 1_000_000]
        );
        assert_eq!(
            (totals[1].calls, totals[1].timed, totals[1].lanes),
            (3, 2, 3)
        );
        let requests = view.requests();
        assert_eq!(
            requests,
            vec![
                RequestHandle {
                    slot: 0,
                    generation: 2
                },
                RequestHandle {
                    slot: 0,
                    generation: 1
                }
            ]
        );
        let text = |spans: Vec<Span<'_>>| {
            spans
                .into_iter()
                .map(|s| s.content.into_owned())
                .collect::<String>()
        };
        assert_eq!(
            text(view.activity(requests[0], 10, &catalog())),
            "·········S"
        );
        assert_eq!(
            text(view.activity(requests[1], 10, &catalog())),
            "·······PP·"
        );
        view.scroll(100);
        assert_eq!(view.offset, 1);
        view.scroll(-100);
        assert_eq!(view.offset, 0);
    }

    #[test]
    fn scheduler_pane_renders_at_terminal_sizes_with_legible_units_and_no_nan() {
        let (view, metrics, history) = fixture();
        let worker = super::worker::WorkerView::default();
        for (width, height) in [(150, 38), (100, 30), (80, 24), (40, 12), (1, 1), (0, 0)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal
                .draw(|frame| {
                    render_pane(
                        frame,
                        "Qwen",
                        &history,
                        &view,
                        &worker,
                        &metrics,
                        Pane::Scheduler,
                    )
                })
                .unwrap();
            let buffer = terminal.backend().buffer();
            let text: String = buffer.content.iter().map(|c| c.symbol()).collect();
            assert!(!text.contains("NaN"));
            assert!(!text.contains("inf"));
            if width >= 80 {
                for label in [
                    "Overview",
                    "Scheduler",
                    "prefill b1 t1024",
                    "speculative b4 d5",
                    "? (learning)",
                    "0.1",
                    "0.2",
                    "retired",
                    "1 untimed",
                ] {
                    assert!(text.contains(label), "missing {label} at {width}x{height}");
                }
            }
            if width >= 150 {
                assert!(text.contains("64.5%"));
                assert!(text.contains("Bursts"));
            }
        }
    }

    #[test]
    fn idle_time_expires_graph_rows_and_finished_requests() {
        let (mut view, metrics, _) = fixture();
        metrics.scheduler_trace.start();
        view.sample(&metrics.scheduler_trace, 30_000_000_000);
        assert!(view.samples.is_empty());
        assert!(view.totals(3).is_empty());
        assert!(view.requests().is_empty());
    }

    #[test]
    fn requests_stop_scanning_history_at_or_above_request_rows_limit() {
        let (_, metrics, history) = fixture();
        let worker = super::worker::WorkerView::default();
        for active in [REQUEST_ROWS, REQUEST_ROWS + 72, crate::execution::REQUEST_LANES] {
            let mut view = SchedulerView {
                now_ns: 10_000_000_000,
                samples: VecDeque::from([
                    sample(9_000_000_000, 0, 99, Some(1_000_000)),
                    sample(9_500_000_000, 1, 100, Some(1_000_000)),
                ]),
                ..Default::default()
            };
            view.detail.at_ns = view.now_ns;
            view.detail.requests = (0..active)
                .map(|slot| {
                    Some(RequestDetail {
                        handle: RequestHandle {
                            slot: slot as u32,
                            generation: 1,
                        },
                        phase: RequestPhase::Decode,
                        consumed: 64,
                        prompt: 60,
                        generated: 4,
                        last_progress_ns: view.now_ns,
                        last_output_ns: Some(view.now_ns),
                        published_deliveries: 1,
                    })
                })
                .collect();
            let rows = view.requests();
            assert_eq!(rows.len(), active, "history rows appended for active={active}");
            assert!(rows.iter().all(|handle| handle.generation == 1));
            let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
            terminal
                .draw(|frame| {
                    render_pane(
                        frame,
                        "Model",
                        &history,
                        &view,
                        &worker,
                        &metrics,
                        Pane::Scheduler,
                    )
                })
                .unwrap();
            let rendered: String = terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert!(
                rendered.contains(&format!("{active} rows (limit)")),
                "missing limit indicator for active={active}"
            );
        }
    }

    fn reference_totals(
        view: &SchedulerView,
        graphs: usize,
    ) -> Vec<(usize, usize, usize, u64, u64, usize)> {
        let mut totals: Vec<_> = (0..graphs)
            .map(|graph| GraphTotal {
                graph,
                ..Default::default()
            })
            .collect();
        for sample in view
            .samples
            .iter()
            .filter(|s| view.now_ns.saturating_sub(s.at_ns) < INTERVAL_NS)
        {
            let Some(total) = totals.get_mut(sample.graph) else {
                continue;
            };
            total.calls += 1;
            total.lanes += sample.generations.iter().filter(|g| **g != 0).count();
            if let Some(ns) = sample.gpu_ns {
                total.timed += 1;
                total.gpu_ns = total.gpu_ns.saturating_add(ns);
                total.max_ns = total.max_ns.max(ns);
            }
        }
        totals.retain(|t| t.calls > 0);
        totals.sort_by_key(|t| (std::cmp::Reverse(t.gpu_ns), t.graph));
        totals
            .into_iter()
            .map(|t| (t.graph, t.calls, t.timed, t.gpu_ns, t.max_ns, t.lanes))
            .collect()
    }

    fn reference_requests(view: &SchedulerView) -> Vec<RequestHandle> {
        let mut rows: Vec<_> = view
            .detail
            .requests
            .iter()
            .flatten()
            .map(|r| r.handle)
            .collect();
        if rows.len() >= REQUEST_ROWS {
            return rows;
        }
        for sample in view.samples.iter().rev() {
            for (slot, generation) in sample.generations.iter().copied().enumerate() {
                if generation == 0 {
                    continue;
                }
                let handle = RequestHandle {
                    slot: slot as u32,
                    generation,
                };
                if !rows.contains(&handle) {
                    rows.push(handle);
                }
                if rows.len() >= REQUEST_ROWS {
                    return rows;
                }
            }
        }
        rows
    }

    fn reference_activity(
        view: &SchedulerView,
        handle: RequestHandle,
        width: usize,
        catalog: &[GraphLabel],
    ) -> Vec<Option<GraphKind>> {
        let mut bins = vec![None; width];
        for sample in &view.samples {
            if sample
                .generations
                .get(handle.slot as usize)
                .copied()
                .unwrap_or(0)
                != handle.generation
            {
                continue;
            }
            let age = view.now_ns.saturating_sub(sample.at_ns);
            if age >= HISTORY_NS || width == 0 {
                continue;
            }
            let column = width - 1 - (age as u128 * width as u128 / HISTORY_NS as u128) as usize;
            if let Some(graph) = catalog.get(sample.graph) {
                let model_work = |kind| {
                    matches!(
                        kind,
                        GraphKind::Prefill
                            | GraphKind::TerminalPrefill
                            | GraphKind::ScoredPrefill
                            | GraphKind::Decode
                            | GraphKind::Speculative
                            | GraphKind::Vision
                    )
                };
                if model_work(graph.kind) || !bins[column].is_some_and(model_work) {
                    bins[column] = Some(graph.kind);
                }
            }
        }
        bins
    }

    #[test]
    fn optimized_requests_totals_and_activities_match_reference_oracle() {
        let mut rng = 0xD45B_0A4D_5C4E_D001u64;
        let mut next_u64 = || {
            rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        let all_kinds = [
            GraphKind::Prefill,
            GraphKind::TerminalPrefill,
            GraphKind::ScoredPrefill,
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Mixed,
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Resume,
            GraphKind::Snapshot,
            GraphKind::Vision,
        ];
        let catalog: Vec<GraphLabel> = all_kinds
            .iter()
            .enumerate()
            .map(|(i, &kind)| GraphLabel {
                name: format!("g{i}"),
                kind,
                batch: 1 + (i % 8),
                tokens: 64,
                prefill: 0,
                packed: 0,
            })
            .collect();

        // Cover:
        // - empty / small / medium / near-limit / over-limit active counts
        // - wrapped VecDeque (both front and back slices non-empty)
        // - slot >= FAST_SLOT_CAP (520), synthetic generation == 0 in detail.requests,
        //   out-of-order timestamps, retired multi-generation reuse on same slot,
        //   and both activity_bins branches (Branch A and Branch B: handles > sample.generations.len()).
        for &(active_count, sample_count, max_lanes, force_high_slot, include_gen_zero) in &[
            (0usize, 0usize, 0usize, false, false),
            (1, 20, 4, false, true),
            (20, 120, 8, false, false),
            (40, 160, 12, false, false),
            (64, 200, 64, false, false),
            (127, 100, 32, true, false),
            (130, 80, 32, false, false),
            (10, 150, 520, true, false),
        ] {
            let now_ns = 25_000_000_000u64;
            let mut view = SchedulerView {
                now_ns,
                ..Default::default()
            };
            view.detail.at_ns = now_ns;
            view.detail.requests = (0..active_count)
                .map(|i| {
                    let slot = if force_high_slot && i + 1 == active_count {
                        (FAST_SLOT_CAP + 8) as u32
                    } else {
                        i as u32
                    };
                    let generation = if include_gen_zero && i == 0 {
                        0
                    } else {
                        1 + (next_u64() % 4)
                    };
                    Some(RequestDetail {
                        handle: RequestHandle { slot, generation },
                        phase: RequestPhase::Decode,
                        consumed: 128,
                        prompt: 100,
                        generated: 28,
                        last_progress_ns: now_ns,
                        last_output_ns: Some(now_ns),
                        published_deliveries: 1,
                    })
                })
                .collect();

            // Force VecDeque wraparound so both front & back slices are populated.
            for k in 0..17 {
                view.samples.push_back(sample(k, 0, 1, None));
            }
            for _ in 0..17 {
                view.samples.pop_front();
            }

            for s in 0..sample_count {
                // Include samples older than HISTORY_NS, between HISTORY_NS and INTERVAL_NS,
                // inside INTERVAL_NS, and slightly out-of-order timestamps.
                let age = (next_u64() % (HISTORY_NS + 2_000_000_000)) as u64;
                let at_ns = now_ns.saturating_sub(age);
                let lane_len = if max_lanes == 0 {
                    0
                } else {
                    1 + (next_u64() as usize % max_lanes)
                };
                let mut gens = vec![0u64; lane_len];
                for g in &mut gens {
                    if next_u64() % 4 == 0 {
                        *g = 1 + (next_u64() % 6);
                    }
                }
                view.samples.push_back(GraphSample {
                    at_ns,
                    fence: crate::cache::Fence(s as u64),
                    graph: (next_u64() as usize) % (catalog.len() + 2),
                    gpu_ns: if next_u64() % 5 == 0 {
                        None
                    } else {
                        Some(100_000 + (next_u64() % 9_000_000))
                    },
                    wall_ns: 1_000_000,
                    queued: false,
                    selection: Default::default(),
                    credit_after_ns: 0.0,
                    generations: gens,
                });
            }

            let got_req = view.requests();
            let exp_req = reference_requests(&view);
            assert_eq!(
                got_req, exp_req,
                "requests mismatch for active={active_count}"
            );

            let got_tot: Vec<_> = view
                .totals(catalog.len())
                .into_iter()
                .map(|t| (t.graph, t.calls, t.timed, t.gpu_ns, t.max_ns, t.lanes))
                .collect();
            let exp_tot = reference_totals(&view, catalog.len());
            assert_eq!(
                got_tot, exp_tot,
                "totals mismatch for active={active_count}"
            );

            let visible = &got_req[..got_req.len().min(48)];
            for &width in &[0usize, 1, 7, 32, 91] {
                let got_bins = view.activity_bins(visible, width, &catalog);
                if width == 0 || visible.is_empty() {
                    assert!(got_bins.is_empty());
                } else {
                    assert_eq!(got_bins.len(), visible.len() * width);
                    for (row_idx, &handle) in visible.iter().enumerate() {
                        let exp_row = reference_activity(&view, handle, width, &catalog);
                        assert_eq!(
                            &got_bins[row_idx * width..(row_idx + 1) * width],
                            exp_row.as_slice(),
                            "activity_bins mismatch for active={active_count} row={row_idx} width={width}"
                        );
                    }
                }
            }

            // Exercise scroll() clamping including down -> up -> 0 fast path.
            view.scroll(1_000);
            assert_eq!(view.offset, exp_req.len().saturating_sub(1));
            view.scroll(-10_000);
            assert_eq!(view.offset, 0);
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for server::dashboard::scheduler A/B"]
    fn bench_dashboard_scheduler_requests_activity_totals_ab() {
        use std::hint::black_box;

        let catalog: Vec<GraphLabel> = (0..200)
            .map(|i| GraphLabel {
                name: format!("graph_{i}"),
                kind: match i % 5 {
                    0 => GraphKind::Prefill,
                    1 => GraphKind::Speculative,
                    2 => GraphKind::Decode,
                    3 => GraphKind::Snapshot,
                    _ => GraphKind::Mixed,
                },
                batch: 1 + (i % 64),
                tokens: 64 * (1 + (i % 8)),
                prefill: if i % 5 == 4 { 512 } else { 0 },
                packed: 0,
            })
            .collect();
        let metrics = Metrics::default();
        metrics.scheduler_trace.catalog.set(catalog).ok().unwrap();

        let active = 64usize;
        let now_ns = 20_000_000_000u64;
        let mut view = SchedulerView {
            now_ns,
            ..Default::default()
        };
        view.detail.at_ns = now_ns;
        view.detail.outstanding = active;
        view.detail.requests = (0..active)
            .map(|slot| {
                Some(RequestDetail {
                    handle: RequestHandle {
                        slot: slot as u32,
                        generation: 10,
                    },
                    phase: RequestPhase::Decode,
                    consumed: 4096,
                    prompt: 4000,
                    generated: 96,
                    last_progress_ns: now_ns - 5_000_000,
                    last_output_ns: Some(now_ns - 5_000_000),
                    published_deliveries: 20,
                })
            })
            .collect();

        // Fill full HISTORY_CAPACITY (16,384 samples spanning 10s, 64 lanes/sample) with a mix
        // of active generation 10 and 24 retired generations (total 88 < REQUEST_ROWS = 128 so
        // `requests()` must traverse history).
        let mut samples = VecDeque::with_capacity(HISTORY_CAPACITY);
        for s in 0..HISTORY_CAPACITY {
            let at_ns = now_ns - HISTORY_NS + 1_000_000 + (s as u64) * 600_000;
            let mut gens = vec![0u64; active];
            for (slot, g) in gens.iter_mut().enumerate() {
                if (s + slot) % 3 != 0 {
                    *g = if s < 4_000 && slot < 24 { 9 } else { 10 };
                }
            }
            samples.push_back(GraphSample {
                at_ns,
                fence: crate::cache::Fence(s as u64),
                graph: s % 200,
                gpu_ns: if s % 10 == 0 {
                    None
                } else {
                    Some(2_500_000 + ((s as u64 % 7) * 500_000))
                },
                wall_ns: 3_000_000,
                queued: false,
                selection: Default::default(),
                credit_after_ns: 0.0,
                generations: gens,
            });
        }
        view.samples = samples;
        let history = History::new(
            Instant::now(),
            Snapshot {
                active: active as u64,
                ..Default::default()
            },
        );
        let worker = super::worker::WorkerView::default();

        // 1. requests() on 16,384 x 64 history (fold every returned row)
        let mut chk_req = 0u64;
        let t0 = Instant::now();
        for _ in 0..20 {
            let r = black_box(&view).requests();
            let mut h = r.len() as u64;
            for req in &r {
                h = h
                    .wrapping_mul(131)
                    .wrapping_add(u64::from(req.slot))
                    .wrapping_mul(131)
                    .wrapping_add(req.generation);
            }
            chk_req = chk_req.wrapping_add(h);
        }
        let req_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 2. totals() on 16,384 samples across 200 graph shapes (fold every graph-total row)
        let mut chk_tot = 0u64;
        let t1 = Instant::now();
        for _ in 0..100 {
            let t = black_box(&view).totals(200);
            let mut h = t.len() as u64;
            for g in &t {
                h = h
                    .wrapping_mul(131)
                    .wrapping_add(g.graph as u64)
                    .wrapping_mul(131)
                    .wrapping_add(g.calls as u64)
                    .wrapping_mul(131)
                    .wrapping_add(g.lanes as u64)
                    .wrapping_mul(131)
                    .wrapping_add(g.timed as u64)
                    .wrapping_mul(131)
                    .wrapping_add(g.gpu_ns)
                    .wrapping_mul(131)
                    .wrapping_add(g.max_ns);
            }
            chk_tot = chk_tot.wrapping_add(h);
        }
        let tot_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // 3. Full render_pane (150x45 -> ~21 visible request rows x 16,384 samples)
        let mut terminal = Terminal::new(TestBackend::new(150, 45)).unwrap();
        let mut chk_ren = 0u64;
        let t2 = Instant::now();
        for _ in 0..20 {
            terminal
                .draw(|frame| {
                    render_pane(
                        frame,
                        "DeepSeek",
                        &history,
                        black_box(&view),
                        &worker,
                        &metrics,
                        Pane::Scheduler,
                    );
                })
                .unwrap();
            let buf = terminal.backend().buffer();
            let mut h = 0u64;
            for cell in &buf.content {
                for b in cell.symbol().bytes() {
                    h = h.wrapping_mul(131).wrapping_add(u64::from(b));
                }
            }
            chk_ren = chk_ren.wrapping_add(h);
        }
        let ren_ms = t2.elapsed().as_secs_f64() * 1000.0;

        assert_ne!(chk_req, 0);
        assert_ne!(chk_tot, 0);
        assert_ne!(chk_ren, 0);

        eprintln!(
            "DASH_SCHED_BENCH req_ms={req_ms:.3} tot_ms={tot_ms:.3} ren_ms={ren_ms:.3} chk=({chk_req},{chk_tot},{chk_ren})"
        );
    }

    #[test]
    fn render_requests_chunked_activity_strips_match_unchunked_bins() {
        let cat = catalog();
        let mut view = SchedulerView {
            now_ns: 10_000_000_000,
            ..Default::default()
        };
        // Populate 128 distinct handles across the last 10 s so an oversized 300x140 terminal
        // exceeds `ACTIVITY_BIN_CELL_CAP` (`128 * ~226 > 16,384`) and exercises multi-strip
        // chunking in `render_requests`.
        let mut gens = vec![0u64; REQUEST_ROWS];
        for (slot, g) in gens.iter_mut().enumerate() {
            *g = (slot as u64) + 1;
        }
        for i in 0..16u64 {
            let mut sample_gens = vec![0u64; REQUEST_ROWS];
            for slot in 0..REQUEST_ROWS {
                if (slot + i as usize) % 3 == 0 {
                    sample_gens[slot] = gens[slot];
                }
            }
            view.samples.push_back(GraphSample {
                at_ns: 1_000_000_000 + i * 500_000_000,
                fence: crate::cache::Fence(i + 1),
                graph: (i as usize) % cat.len(),
                gpu_ns: Some(2_000_000),
                wall_ns: 2_500_000,
                queued: false,
                selection: Default::default(),
                credit_after_ns: 0.0,
                generations: sample_gens,
            });
        }
        let handles = view.requests();
        assert_eq!(handles.len(), REQUEST_ROWS);

        let width = 220usize;
        assert!(handles.len() * width > ACTIVITY_BIN_CELL_CAP);
        let unchunked = view.activity_bins(&handles, width, &cat);
        let strip_rows = (ACTIVITY_BIN_CELL_CAP / width).max(1);
        assert!(strip_rows < handles.len());
        let mut chunked = Vec::with_capacity(handles.len() * width);
        for chunk in handles.chunks(strip_rows) {
            chunked.extend(view.activity_bins(chunk, width, &cat));
        }
        assert_eq!(chunked, unchunked);

        // Also render through `render_requests` at 300x140 (multi-strip) and 60x20 (width == 0).
        let mut wide_term = Terminal::new(TestBackend::new(300, 140)).unwrap();
        wide_term
            .draw(|frame| {
                let area = frame.area();
                view.render_requests(frame, area, &cat);
            })
            .unwrap();
        let mut narrow_term = Terminal::new(TestBackend::new(40, 20)).unwrap();
        narrow_term
            .draw(|frame| {
                let area = frame.area();
                view.render_requests(frame, area, &cat);
            })
            .unwrap();
    }
}
