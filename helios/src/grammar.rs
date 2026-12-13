/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native JSON-schema and llguidance Lark constraints over exact tokenizer bytes.

use std::borrow::{Borrow, Cow};
use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use llguidance::api::{GrammarWithLexer, ParserLimits, TopLevelGrammar};
use llguidance::earley::ParserStats;
use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory, TokenParser, token_bytes_from_tokenizer_json};
use serde_json::Value;
use tokenizers::Tokenizer;
use twox_hash::XxHash3_64;

use crate::{AdmissionError, Error, Failure, Result};

#[cfg(feature = "server")]
pub(crate) mod strict;

const MAX_GRAMMAR_BYTES: usize = 262_144;
const MAX_SCHEMA_NODES: usize = 8_192;
const MAX_SCHEMA_DEPTH: usize = 64;
const REQUEST_GRAMMAR_CACHE_CAP: usize = 256;
const TEXT_GRAMMAR_CACHE_CAP: usize = 512;
const VALIDATION_REGEX_CACHE_CAP: usize = 512;
const MAX_CACHED_GRAMMAR_KEY_BYTES: usize = MAX_GRAMMAR_BYTES * 4;
/// Combined worst-case grammar-compiler cache ceiling across all three pools is
/// `116 MiB` (`48 MiB` request + `64 MiB` text + `4 MiB` validation regex).
///
/// Sized to align with `REQUEST_GRAMMAR_CACHE_CAP = 256` on a 129,280-vocab
/// tokenizer: `bench_grammar_request_cache_256_distinct_schemas_129k_vocab`
/// measures `33.88 MiB` (`135.5 KiB/entry`) for 256 5-field JSON schemas (a
/// `32 MiB` cap evicts 15 entries at `241/256`), leaving `~14 MiB` of
/// headroom for larger composite `OutputEnvelope` + tool request templates
/// (`~150–180 KiB/entry`, including the 16.2 KiB initial mask buffer, compiled
/// lexer DFA, and post-`refresh_mask()` Earley step tables).
const MAX_REQUEST_CACHE_BYTES: usize = 48 * 1024 * 1024;
/// Sized to align with `TEXT_GRAMMAR_CACHE_CAP = 512` (measured `58.28 MiB`, `116.6 KiB/tool`
/// on 129,280-vocab strict-tool schemas in `bench_grammar_text_cache_512_distinct_tools_129k_vocab`)
/// so multi-tenant toolsets do not prematurely thrash.
const MAX_TEXT_CACHE_BYTES: usize = 64 * 1024 * 1024;
const MAX_VALIDATION_REGEX_CACHE_BYTES: usize = 4 * 1024 * 1024;
/// Minimum estimated heap footprint for a compiled `llguidance` `Matcher` (Earley tables +
/// compiled regex derivatives + lexer state) when `ParserStats` reports few initial rows.
const MATCHER_BASE_ESTIMATE_BYTES: usize = 16 * 1024;
/// Conservative per-lexer-state estimate matching `llguidance`'s documented ~1–2 KiB/state bound.
const MATCHER_BYTES_PER_LEXER_OP: usize = 1024;
const MATCHER_BYTES_PER_LEXEME: usize = 1024;
const MATCHER_BYTES_PER_ROW: usize = 256;
const MATCHER_BYTES_PER_ITEM: usize = 64;
const MATCHER_MAX_LEXER_OPS_CAP: usize = 32_768;

/// Conservative per-AST-node metadata overhead layered on top of `RegexVec::num_bytes()`.
const MATCHER_BYTES_PER_AST_NODE: usize = 32;

/// JSON Schema keywords whose relative ordering affects `llguidance::json::schema`
/// `compile_contents_map` applicator intersection order (and therefore derived object
/// property emission order). Objects containing any of these keep their original key order.
///
/// Mirrors `in_place_applicator_kwds` in pinned `llguidance =1.9.1` (`src/json/schema.rs:663`,
/// declared with exact `=1.9.1` pin in `helios/Cargo.toml`). Any upgrade of `llguidance` must
/// re-audit `in_place_applicator_kwds` and update both this list and the pinned-version test
/// `order_sensitive_schema_applicators_match_pinned_llguidance_version`.
const ORDER_SENSITIVE_SCHEMA_APPLICATORS: &[&str] =
    &["const", "enum", "allOf", "anyOf", "oneOf", "$ref"];

/// Zero-clone `serde::Serialize` wrapper that canonicalizes order-independent JSON Schema
/// keyword sets while strictly preserving declaration order for `"properties"`,
/// `"patternProperties"`, literal `"const"`/`"enum"` objects, and objects containing
/// order-sensitive applicators (`const`, `enum`, `allOf`, `anyOf`, `oneOf`, `$ref`).
struct CanonicalSchema<'a> {
    value: &'a Value,
    depth: usize,
}

#[inline]
fn serialize_canonical_schema_entry<M: serde::ser::SerializeMap>(
    map: &mut M,
    key: &str,
    val: &Value,
    depth: usize,
) -> std::result::Result<(), M::Error> {
    match key {
        "additionalProperties"
        | "additionalItems"
        | "contains"
        | "propertyNames"
        | "not"
        | "if"
        | "then"
        | "else"
        | "unevaluatedProperties"
        | "unevaluatedItems"
        | "contentSchema" => map.serialize_entry(
            key,
            &CanonicalSchema {
                value: val,
                depth: depth + 1,
            },
        ),
        "items" => match val {
            Value::Object(_) => map.serialize_entry(
                key,
                &CanonicalSchema {
                    value: val,
                    depth: depth + 1,
                },
            ),
            Value::Array(arr) => map.serialize_entry(
                key,
                &CanonicalSchemaSeq {
                    items: arr,
                    depth: depth + 1,
                },
            ),
            _ => map.serialize_entry(key, val),
        },
        "prefixItems" | "allOf" | "anyOf" | "oneOf" => match val {
            Value::Array(arr) => map.serialize_entry(
                key,
                &CanonicalSchemaSeq {
                    items: arr,
                    depth: depth + 1,
                },
            ),
            _ => map.serialize_entry(key, val),
        },
        // `llguidance` compiles `properties` and `patternProperties` through an `IndexMap`
        // and enforces property emission order; preserve their exact key order while
        // canonicalizing each property's child schema.
        "properties"
        | "patternProperties"
        | "dependentSchemas"
        | "$defs"
        | "definitions" => match val {
            Value::Object(child_map) => map.serialize_entry(
                key,
                &CanonicalSchemaMap {
                    entries: child_map,
                    depth: depth + 1,
                },
            ),
            _ => map.serialize_entry(key, val),
        },
        _ => map.serialize_entry(key, val),
    }
}

impl serde::Serialize for CanonicalSchema<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        const INLINE_SORT_KEYS: usize = 16;
        if self.depth > MAX_SCHEMA_DEPTH * 2 {
            return self.value.serialize(serializer);
        }
        let Value::Object(obj) = self.value else {
            return self.value.serialize(serializer);
        };
        let len = obj.len();
        let mut map = serializer.serialize_map(Some(len))?;
        if len <= 1 {
            for (key, val) in obj {
                serialize_canonical_schema_entry(&mut map, key.as_str(), val, self.depth)?;
            }
            return map.end();
        }
        // Single pass over keys avoids 6 separate `IndexMap::contains_key` hash
        // probes and skips sorting when keys are already in bytewise order.
        // Complete the scan rather than breaking early on `has_applicator` so
        // `is_sorted` always reflects the entire key sequence.
        let mut has_applicator = false;
        let mut is_sorted = true;
        let mut prev: &str = "";
        for key in obj.keys() {
            let ks = key.as_str();
            if ORDER_SENSITIVE_SCHEMA_APPLICATORS.contains(&ks) {
                has_applicator = true;
            }
            if ks < prev {
                is_sorted = false;
            }
            prev = ks;
        }
        if has_applicator || is_sorted {
            for (key, val) in obj {
                serialize_canonical_schema_entry(&mut map, key.as_str(), val, self.depth)?;
            }
        } else if len <= INLINE_SORT_KEYS {
            let mut entries: [(&str, &Value); INLINE_SORT_KEYS] = [("", &Value::Null); INLINE_SORT_KEYS];
            for (slot, (k, v)) in entries.iter_mut().zip(obj.iter()) {
                *slot = (k.as_str(), v);
            }
            entries[..len].sort_unstable_by_key(|(k, _)| *k);
            for &(key, val) in &entries[..len] {
                serialize_canonical_schema_entry(&mut map, key, val, self.depth)?;
            }
        } else {
            let mut entries: Vec<(&str, &Value)> =
                obj.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            for (key, val) in entries {
                serialize_canonical_schema_entry(&mut map, key, val, self.depth)?;
            }
        }
        map.end()
    }
}

struct CanonicalSchemaSeq<'a> {
    items: &'a [Value],
    depth: usize,
}

impl serde::Serialize for CanonicalSchemaSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.items.len()))?;
        for item in self.items {
            seq.serialize_element(&CanonicalSchema {
                value: item,
                depth: self.depth,
            })?;
        }
        seq.end()
    }
}

struct CanonicalSchemaMap<'a> {
    entries: &'a serde_json::Map<String, Value>,
    depth: usize,
}

impl serde::Serialize for CanonicalSchemaMap<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.entries.len()))?;
        for (k, v) in self.entries {
            map.serialize_entry(
                k,
                &CanonicalSchema {
                    value: v,
                    depth: self.depth,
                },
            )?;
        }
        map.end()
    }
}

struct CanonicalGrammarWithLexer<'a>(&'a GrammarWithLexer);

impl serde::Serialize for CanonicalGrammarWithLexer<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        // Exhaustive destructuring ensures any new `GrammarWithLexer` field in `llguidance`
        // causes a compile error instead of silently falling out of the cache key.
        let GrammarWithLexer {
            name,
            json_schema,
            lark_grammar,
        } = self.0;
        let mut st = serializer.serialize_struct("GrammarWithLexer", 3)?;
        st.serialize_field("name", name)?;
        match json_schema {
            Some(schema) => st.serialize_field(
                "json_schema",
                &CanonicalSchema {
                    value: schema,
                    depth: 0,
                },
            )?,
            None => st.serialize_field("json_schema", &None::<()>) ?,
        }
        st.serialize_field("lark_grammar", lark_grammar)?;
        st.end()
    }
}

struct CanonicalTopLevelGrammar<'a>(&'a TopLevelGrammar);

impl serde::Serialize for CanonicalTopLevelGrammar<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeSeq, SerializeStruct};
        struct BorrowedSlice<'a>(&'a [GrammarWithLexer]);
        impl serde::Serialize for BorrowedSlice<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                for g in self.0 {
                    seq.serialize_element(&CanonicalGrammarWithLexer(g))?;
                }
                seq.end()
            }
        }
        let TopLevelGrammar {
            grammars,
            max_tokens,
        } = self.0;
        let mut st = serializer.serialize_struct("TopLevelGrammar", 2)?;
        st.serialize_field("grammars", &BorrowedSlice(grammars))?;
        st.serialize_field("max_tokens", max_tokens)?;
        st.end()
    }
}

/// Zero-clone borrowed equivalent of `TopLevelGrammar::from_json_schema(schema.clone())`
/// matching `CanonicalTopLevelGrammar` byte-for-byte without cloning `schema` on cache hits.
struct CanonicalSingleJsonSchema<'a>(&'a Value);

impl serde::Serialize for CanonicalSingleJsonSchema<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeSeq, SerializeStruct};
        struct OneEntry<'a>(&'a Value);
        impl serde::Serialize for OneEntry<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut st = serializer.serialize_struct("GrammarWithLexer", 3)?;
                st.serialize_field("name", &Some("json_schema"))?;
                st.serialize_field(
                    "json_schema",
                    &CanonicalSchema {
                        value: self.0,
                        depth: 0,
                    },
                )?;
                st.serialize_field("lark_grammar", &None::<&str>)?;
                st.end()
            }
        }
        struct OneSeq<'a>(&'a Value);
        impl serde::Serialize for OneSeq<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(1))?;
                seq.serialize_element(&OneEntry(self.0))?;
                seq.end()
            }
        }
        let mut st = serializer.serialize_struct("TopLevelGrammar", 2)?;
        st.serialize_field("grammars", &OneSeq(self.0))?;
        st.serialize_field("max_tokens", &None::<usize>)?;
        st.end()
    }
}

/// Zero-clone borrowed equivalent of `TopLevelGrammar::from_lark(source.to_owned())`
/// matching `CanonicalTopLevelGrammar` byte-for-byte without cloning `source` on cache hits.
struct CanonicalSingleLark<'a>(&'a str);

impl serde::Serialize for CanonicalSingleLark<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeSeq, SerializeStruct};
        struct OneEntry<'a>(&'a str);
        impl serde::Serialize for OneEntry<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut st = serializer.serialize_struct("GrammarWithLexer", 3)?;
                st.serialize_field("name", &Some("lark_grammar"))?;
                st.serialize_field("json_schema", &None::<()>)?;
                st.serialize_field("lark_grammar", &Some(self.0))?;
                st.end()
            }
        }
        struct OneSeq<'a>(&'a str);
        impl serde::Serialize for OneSeq<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                let mut seq = serializer.serialize_seq(Some(1))?;
                seq.serialize_element(&OneEntry(self.0))?;
                seq.end()
            }
        }
        let mut st = serializer.serialize_struct("TopLevelGrammar", 2)?;
        st.serialize_field("grammars", &OneSeq(self.0))?;
        st.serialize_field("max_tokens", &None::<usize>)?;
        st.end()
    }
}

/// Per-process randomly seeded fast hasher for grammar cache tables (`0` `unsafe`).
/// Keys already carry a 64-bit `XxHash3_64` digest; mixing with a process-random
/// seed preserves hash-table unpredictability while avoiding SipHash-1-3 overhead.
#[derive(Clone, Copy)]
struct GrammarKeyBuildHasher {
    seed: u64,
}

impl Default for GrammarKeyBuildHasher {
    #[inline]
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| {
            let s = RandomState::new();
            let mut h = s.build_hasher();
            h.write_u64(0x9e37_79b9_7f4a_7c15);
            h.finish()
        });
        Self { seed }
    }
}

struct GrammarKeyHasher(u64);

impl GrammarKeyHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        let mut z = (self.0 ^ word).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.0 = z ^ (z >> 31);
    }
}

impl Hasher for GrammarKeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.mix(u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
}

impl BuildHasher for GrammarKeyBuildHasher {
    type Hasher = GrammarKeyHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        GrammarKeyHasher(self.seed)
    }
}

/// Zero-`unsafe` borrowed lookup trait enabling `HashMap<GrammarCacheKey, ...>`
/// probes directly from a thread-local scratch slice without allocating an
/// `Arc<[u8]>` on cache hits.
trait KeyLookup {
    fn key_hash(&self) -> u64;
    fn key_bytes(&self) -> &[u8];
}

impl PartialEq for dyn KeyLookup + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.key_hash() == other.key_hash() && self.key_bytes() == other.key_bytes()
    }
}

impl Eq for dyn KeyLookup + '_ {}

impl Hash for dyn KeyLookup + '_ {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.key_hash());
    }
}

#[derive(Clone, Copy)]
struct BorrowedGrammarKey<'a> {
    hash: u64,
    bytes: &'a [u8],
}

impl<'a> BorrowedGrammarKey<'a> {
    #[inline]
    fn from_slice(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() > MAX_CACHED_GRAMMAR_KEY_BYTES {
            return None;
        }
        Some(Self {
            hash: XxHash3_64::oneshot(bytes),
            bytes,
        })
    }

    #[inline]
    fn to_owned_key(self) -> GrammarCacheKey {
        GrammarCacheKey {
            hash: self.hash,
            bytes: Arc::from(self.bytes),
        }
    }
}

impl KeyLookup for BorrowedGrammarKey<'_> {
    #[inline]
    fn key_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn key_bytes(&self) -> &[u8] {
        self.bytes
    }
}

const TLS_KEY_BUF_CAP_LIMIT: usize = 64 * 1024;

thread_local! {
    static GRAMMAR_KEY_BUF: RefCell<Vec<u8>> = RefCell::new(Vec::with_capacity(512));
}

struct TlsBufResetGuard<'a>(&'a mut Vec<u8>);

impl Drop for TlsBufResetGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.clear();
        if self.0.capacity() > TLS_KEY_BUF_CAP_LIMIT {
            *self.0 = Vec::with_capacity(512);
        }
    }
}

/// Serialize `ctx` via `write` into a bounded thread-local buffer and pass a
/// borrowed cache key alongside `ctx` to `f`, avoiding per-lookup `Vec<u8>` and
/// `Arc<[u8]>` allocations on non-reentrant cache hits without cloning owned
/// inputs like `TopLevelGrammar`. Defensive re-entrant calls (none exist among
/// current admission callers) take the `try_borrow_mut` fallback and allocate a
/// local `Vec`.
fn with_serialized_key_with<C, R>(
    ctx: C,
    write: impl FnOnce(&C, &mut Vec<u8>) -> serde_json::Result<()>,
    f: impl FnOnce(Option<BorrowedGrammarKey<'_>>, C) -> R,
) -> R {
    GRAMMAR_KEY_BUF.with(|cell| {
        if let Ok(mut borrowed) = cell.try_borrow_mut() {
            let guard = TlsBufResetGuard(&mut borrowed);
            let key = write(&ctx, guard.0)
                .ok()
                .and_then(|()| BorrowedGrammarKey::from_slice(guard.0.as_slice()));
            f(key, ctx)
        } else {
            let mut local = Vec::with_capacity(512);
            let key = write(&ctx, &mut local)
                .ok()
                .and_then(|()| BorrowedGrammarKey::from_slice(local.as_slice()));
            f(key, ctx)
        }
    })
}

fn with_serialized_key<T: serde::Serialize, R>(
    value: &T,
    f: impl FnOnce(Option<BorrowedGrammarKey<'_>>) -> R,
) -> R {
    with_serialized_key_with(
        value,
        |v, buf| serde_json::to_writer(buf, *v),
        |key, _| f(key),
    )
}

#[derive(Clone, Debug)]
struct GrammarCacheKey {
    hash: u64,
    bytes: Arc<[u8]>,
}

impl GrammarCacheKey {
    #[cfg(test)]
    fn from_bytes(bytes: Vec<u8>) -> Option<Self> {
        if bytes.len() > MAX_CACHED_GRAMMAR_KEY_BYTES {
            return None;
        }
        let hash = XxHash3_64::oneshot(&bytes);
        Some(Self {
            hash,
            bytes: Arc::from(bytes),
        })
    }

    #[cfg(test)]
    fn from_grammar(grammar: &TopLevelGrammar) -> Option<Self> {
        let mut bytes = Vec::with_capacity(512);
        serde_json::to_writer(&mut bytes, &CanonicalTopLevelGrammar(grammar)).ok()?;
        Self::from_bytes(bytes)
    }

    #[cfg(test)]
    fn from_json_schema(schema: &Value) -> Option<Self> {
        let mut bytes = Vec::with_capacity(512);
        serde_json::to_writer(&mut bytes, &CanonicalSingleJsonSchema(schema)).ok()?;
        Self::from_bytes(bytes)
    }

    #[cfg(test)]
    #[inline]
    fn as_borrowed(&self) -> BorrowedGrammarKey<'_> {
        BorrowedGrammarKey {
            hash: self.hash,
            bytes: &self.bytes,
        }
    }
}

impl KeyLookup for GrammarCacheKey {
    #[inline]
    fn key_hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn key_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl<'a> Borrow<dyn KeyLookup + 'a> for GrammarCacheKey {
    #[inline]
    fn borrow(&self) -> &(dyn KeyLookup + 'a) {
        self
    }
}

impl PartialEq for GrammarCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash && self.bytes.as_ref() == other.bytes.as_ref()
    }
}

impl Eq for GrammarCacheKey {}

impl Hash for GrammarCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash);
    }
}

fn estimate_parser_stats_bytes(stats: &ParserStats) -> usize {
    let lexer_est = stats
        .lexer_ops
        .min(MATCHER_MAX_LEXER_OPS_CAP)
        .saturating_mul(MATCHER_BYTES_PER_LEXER_OP);
    let lexeme_est = stats.num_lexemes.saturating_mul(MATCHER_BYTES_PER_LEXEME);
    let row_est = stats
        .rows
        .max(stats.cached_rows)
        .saturating_mul(MATCHER_BYTES_PER_ROW);
    let item_est = stats.all_items.saturating_mul(MATCHER_BYTES_PER_ITEM);
    lexer_est
        .saturating_add(lexeme_est)
        .saturating_add(row_est)
        .saturating_add(item_est)
}

/// Resident heap-byte estimate for a freshly compiled `llguidance` `TokenParser` derived
/// directly from its compiled lexer DFA (`RegexVec::num_bytes`), AST nodes, Earley row tables,
/// and debug grammar buffer so never-stepped `TextGrammar` templates reflect real compiled
/// footprint rather than empty `last_step_stats()`.
fn estimate_token_parser_bytes(parser: &TokenParser, key_len: usize) -> usize {
    let lexer = parser.parser.lexer_stats();
    let lexer_dfa_bytes = lexer.num_bytes.saturating_add(
        lexer
            .num_ast_nodes
            .saturating_mul(MATCHER_BYTES_PER_AST_NODE),
    );
    let parser_table_bytes = estimate_parser_stats_bytes(parser.parser.stats());
    let base = std::mem::size_of::<TokenParser>()
        .saturating_add(parser.dbg_grammar.capacity())
        .saturating_add(key_len.saturating_mul(2).max(MATCHER_BASE_ESTIMATE_BYTES));
    base.saturating_add(lexer_dfa_bytes)
        .saturating_add(parser_table_bytes)
}

/// Resident heap-byte estimate for a cached `RequestGrammar` template (initial vocabulary mask
/// buffer, compiled `TokenParser` DFA/tables, plus post-`refresh_mask()` step allocation).
fn estimate_request_grammar_bytes(request: &RequestGrammar, compiled_parser_bytes: usize) -> usize {
    let mask_bytes = request
        .mask
        .capacity()
        .saturating_mul(std::mem::size_of::<i32>());
    let step_bytes = request
        .matcher
        .last_step_stats()
        .map_or(0, estimate_parser_stats_bytes);
    std::mem::size_of::<RequestGrammar>()
        .saturating_add(mask_bytes)
        .saturating_add(compiled_parser_bytes)
        .saturating_add(step_bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InsertOutcome {
    Inserted { evicted: u64 },
    Updated,
    SkippedOversize,
}

const LRU_NONE: u32 = u32::MAX;

struct LruSlot<V> {
    key: GrammarCacheKey,
    value: V,
    resident_bytes: usize,
    prev: u32,
    next: u32,
}

/// O(1) bounded LRU backed by a compact `u32` slot-arena and intrusive
/// doubly-linked MRU (`head`) to LRU (`tail`) pointers (`0` `unsafe`).
struct BoundedGrammarLru<V> {
    cap: usize,
    max_bytes: usize,
    resident_bytes: usize,
    entries: HashMap<GrammarCacheKey, u32, GrammarKeyBuildHasher>,
    slots: Vec<Option<LruSlot<V>>>,
    free_slots: Vec<u32>,
    head: u32,
    tail: u32,
}

impl<V: Clone> BoundedGrammarLru<V> {
    fn new(cap: usize, max_bytes: usize) -> Self {
        Self {
            cap: cap.max(1),
            max_bytes,
            resident_bytes: 0,
            entries: HashMap::with_hasher(GrammarKeyBuildHasher::default()),
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: LRU_NONE,
            tail: LRU_NONE,
        }
    }

    #[inline]
    fn move_to_head(&mut self, slot_idx: u32) {
        if self.head == slot_idx {
            return;
        }
        let (prev, next) = {
            let slot = self.slots[slot_idx as usize]
                .as_ref()
                .expect("occupied LRU slot");
            (slot.prev, slot.next)
        };
        if prev != LRU_NONE {
            self.slots[prev as usize]
                .as_mut()
                .expect("occupied prev LRU slot")
                .next = next;
        }
        if next != LRU_NONE {
            self.slots[next as usize]
                .as_mut()
                .expect("occupied next LRU slot")
                .prev = prev;
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize]
                .as_mut()
                .expect("occupied head LRU slot")
                .prev = slot_idx;
        }
        let slot = self.slots[slot_idx as usize]
            .as_mut()
            .expect("occupied LRU slot");
        slot.prev = LRU_NONE;
        slot.next = old_head;
        self.head = slot_idx;
        if self.tail == LRU_NONE {
            self.tail = slot_idx;
        }
    }

    #[inline]
    fn pop_tail(&mut self) -> Option<LruSlot<V>> {
        let tail_idx = self.tail;
        if tail_idx == LRU_NONE {
            return None;
        }
        let slot = self.slots[tail_idx as usize].take()?;
        self.free_slots.push(tail_idx);
        let prev = slot.prev;
        self.tail = prev;
        if prev != LRU_NONE {
            self.slots[prev as usize]
                .as_mut()
                .expect("occupied prev LRU slot")
                .next = LRU_NONE;
        } else {
            self.head = LRU_NONE;
        }
        Some(slot)
    }

    #[inline]
    fn get_borrowed(&mut self, key: &dyn KeyLookup) -> Option<V> {
        let &slot_idx = self.entries.get(key)?;
        self.move_to_head(slot_idx);
        self.slots[slot_idx as usize]
            .as_ref()
            .map(|slot| slot.value.clone())
    }

    #[cfg(test)]
    fn get(&mut self, key: &GrammarCacheKey) -> Option<V> {
        self.get_borrowed(key)
    }

    /// Insert `value` with estimated `value_bytes`, charging `key.bytes.len() + value_bytes`
    /// against `max_bytes`. Returns whether the entry was inserted (with LRU victim count),
    /// refreshed in place, or skipped because it exceeded `max_bytes`.
    fn insert(&mut self, key: GrammarCacheKey, value: V, value_bytes: usize) -> InsertOutcome {
        let entry_bytes = key.bytes.len().saturating_add(value_bytes);
        if entry_bytes > self.max_bytes {
            return InsertOutcome::SkippedOversize;
        }
        if let Some(&slot_idx) = self.entries.get(&key) {
            self.move_to_head(slot_idx);
            return InsertOutcome::Updated;
        }
        let mut evicted = 0u64;
        while !self.entries.is_empty()
            && (self.entries.len() >= self.cap
                || self.resident_bytes.saturating_add(entry_bytes) > self.max_bytes)
        {
            let Some(victim) = self.pop_tail() else {
                break;
            };
            self.entries.remove(&victim.key);
            self.resident_bytes = self.resident_bytes.saturating_sub(victim.resident_bytes);
            evicted += 1;
        }
        let slot_idx = if let Some(idx) = self.free_slots.pop() {
            idx
        } else {
            let idx = u32::try_from(self.slots.len()).expect("LRU slot count fits u32");
            self.slots.push(None);
            idx
        };
        let old_head = self.head;
        if old_head != LRU_NONE {
            self.slots[old_head as usize]
                .as_mut()
                .expect("occupied head LRU slot")
                .prev = slot_idx;
        } else {
            self.tail = slot_idx;
        }
        self.head = slot_idx;
        self.slots[slot_idx as usize] = Some(LruSlot {
            key: key.clone(),
            value,
            resident_bytes: entry_bytes,
            prev: LRU_NONE,
            next: old_head,
        });
        self.entries.insert(key, slot_idx);
        self.resident_bytes = self.resident_bytes.saturating_add(entry_bytes);
        InsertOutcome::Inserted { evicted }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }
}

enum FlightOutcome<V> {
    Pending,
    Ready(Option<V>),
}

struct InFlightCompile<V> {
    outcome: Mutex<FlightOutcome<V>>,
    ready: Condvar,
    #[cfg(test)]
    waiters: AtomicUsize,
    #[cfg(test)]
    waiter_cv: Condvar,
}

impl<V: Clone> InFlightCompile<V> {
    fn new() -> Self {
        Self {
            outcome: Mutex::new(FlightOutcome::Pending),
            ready: Condvar::new(),
            #[cfg(test)]
            waiters: AtomicUsize::new(0),
            #[cfg(test)]
            waiter_cv: Condvar::new(),
        }
    }

    fn wait(&self) -> Option<V> {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        #[cfg(test)]
        let mut counted = false;
        loop {
            match &*guard {
                FlightOutcome::Pending => {
                    #[cfg(test)]
                    if !counted {
                        self.waiters.fetch_add(1, Ordering::SeqCst);
                        counted = true;
                        self.waiter_cv.notify_all();
                    }
                    guard = self
                        .ready
                        .wait(guard)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                FlightOutcome::Ready(val) => return val.clone(),
            }
        }
    }

    #[cfg(test)]
    fn wait_for_parked_waiters(&self, expected: usize) {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while self.waiters.load(Ordering::SeqCst) < expected {
            guard = self
                .waiter_cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn complete(&self, value: Option<V>) {
        let mut guard = self
            .outcome
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = FlightOutcome::Ready(value);
        self.ready.notify_all();
    }
}

struct SingleFlightState<V> {
    lru: BoundedGrammarLru<V>,
    in_flight: HashMap<GrammarCacheKey, Arc<InFlightCompile<V>>, GrammarKeyBuildHasher>,
}

#[derive(Default)]
struct CachePoolCounters {
    hits: AtomicU64,
    misses: AtomicU64,
    coalesced: AtomicU64,
    evictions: AtomicU64,
    skipped_oversize_key: AtomicU64,
    skipped_oversize_value: AtomicU64,
    entries: AtomicUsize,
    resident_bytes: AtomicUsize,
}

impl CachePoolCounters {
    fn snapshot(&self) -> GrammarCachePoolStats {
        GrammarCachePoolStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            coalesced: self.coalesced.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            skipped_oversize_key: self.skipped_oversize_key.load(Ordering::Relaxed),
            skipped_oversize_value: self.skipped_oversize_value.load(Ordering::Relaxed),
            entries: self.entries.load(Ordering::Relaxed),
            resident_bytes: self.resident_bytes.load(Ordering::Relaxed),
        }
    }
}

struct SingleFlightCache<V> {
    state: Mutex<SingleFlightState<V>>,
    counters: CachePoolCounters,
}

struct FlightCleanupGuard<'a, V: Clone> {
    cache: &'a SingleFlightCache<V>,
    key: GrammarCacheKey,
    flight: Arc<InFlightCompile<V>>,
    finished: bool,
}

impl<V: Clone> Drop for FlightCleanupGuard<'_, V> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        {
            let mut state = self
                .cache
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if state
                .in_flight
                .get(&self.key)
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.flight))
            {
                state.in_flight.remove(&self.key);
            }
        }
        self.flight.complete(None);
    }
}

impl<V: Clone> SingleFlightCache<V> {
    fn new(cap: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(SingleFlightState {
                lru: BoundedGrammarLru::new(cap, max_bytes),
                in_flight: HashMap::with_hasher(GrammarKeyBuildHasher::default()),
            }),
            counters: CachePoolCounters::default(),
        }
    }

    fn snapshot(&self) -> GrammarCachePoolStats {
        self.counters.snapshot()
    }

    #[cfg(test)]
    fn wait_for_parked_waiters(&self, key: &GrammarCacheKey, expected: usize) {
        let flight = {
            let state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state
                .in_flight
                .get(key)
                .cloned()
                .expect("expected active in-flight compile entry for key")
        };
        flight.wait_for_parked_waiters(expected);
    }

    #[cfg(test)]
    fn get_or_compile<F>(&self, key: Option<GrammarCacheKey>, compile: F) -> Result<V>
    where
        F: FnOnce() -> Result<(V, usize)>,
    {
        self.get_or_compile_borrowed(key.as_ref().map(GrammarCacheKey::as_borrowed), |_| {
            compile()
        })
    }

    /// Look up borrowed `key` with zero heap allocation on hit or in-flight
    /// coalescing, promoting to an owned `GrammarCacheKey` only on cache miss.
    /// Errors never enter the cache and wake followers to run `compile`
    /// independently so each caller observes its exact error.
    fn get_or_compile_borrowed<F>(
        &self,
        key: Option<BorrowedGrammarKey<'_>>,
        compile: F,
    ) -> Result<V>
    where
        F: FnOnce(usize) -> Result<(V, usize)>,
    {
        let Some(borrowed) = key else {
            self.counters.misses.fetch_add(1, Ordering::Relaxed);
            self.counters
                .skipped_oversize_key
                .fetch_add(1, Ordering::Relaxed);
            return compile(0).map(|(v, _)| v);
        };
        let key_len = borrowed.bytes.len();
        let lookup: &dyn KeyLookup = &borrowed;

        let existing_flight = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(hit) = state.lru.get_borrowed(lookup) {
                self.counters.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(hit);
            }
            if let Some(flight) = state.in_flight.get(lookup).cloned() {
                Some(flight)
            } else {
                let owned_key = borrowed.to_owned_key();
                let flight = Arc::new(InFlightCompile::new());
                state
                    .in_flight
                    .insert(owned_key.clone(), Arc::clone(&flight));
                drop(state);
                let mut guard = FlightCleanupGuard {
                    cache: self,
                    key: owned_key.clone(),
                    flight: Arc::clone(&flight),
                    finished: false,
                };
                self.counters.misses.fetch_add(1, Ordering::Relaxed);
                let (value, value_bytes) = compile(key_len)?;
                {
                    let mut state = self
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if state
                        .in_flight
                        .get(&owned_key)
                        .is_some_and(|cur| Arc::ptr_eq(cur, &flight))
                    {
                        state.in_flight.remove(&owned_key);
                    }
                    match state.lru.insert(owned_key, value.clone(), value_bytes) {
                        InsertOutcome::Inserted { evicted } if evicted > 0 => {
                            self.counters
                                .evictions
                                .fetch_add(evicted, Ordering::Relaxed);
                        }
                        InsertOutcome::Inserted { .. } | InsertOutcome::Updated => {}
                        InsertOutcome::SkippedOversize => {
                            self.counters
                                .skipped_oversize_value
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    self.counters
                        .entries
                        .store(state.lru.len(), Ordering::Relaxed);
                    self.counters
                        .resident_bytes
                        .store(state.lru.resident_bytes, Ordering::Relaxed);
                }
                guard.finished = true;
                flight.complete(Some(value.clone()));
                return Ok(value);
            }
        };

        // Follower path: wait outside `self.state` mutex until leader finishes.
        if let Some(flight) = existing_flight
            && let Some(template) = flight.wait()
        {
            self.counters.coalesced.fetch_add(1, Ordering::Relaxed);
            return Ok(template);
        }

        // Leader errored or panicked; compile independently without caching errors.
        self.counters.misses.fetch_add(1, Ordering::Relaxed);
        compile(key_len).map(|(v, _)| v)
    }
}

/// Snapshot of a single `GrammarCompiler` cache pool's production counters and resident size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct GrammarCachePoolStats {
    pub hits: u64,
    pub misses: u64,
    pub coalesced: u64,
    pub evictions: u64,
    /// Compiles bypassed from LRU storage because the canonical cache key exceeded
    /// `MAX_CACHED_GRAMMAR_KEY_BYTES` or failed serialization.
    pub skipped_oversize_key: u64,
    /// Compiles bypassed from LRU storage because `key.bytes.len() + value_bytes` exceeded the
    /// pool's resident byte budget (concurrent waiters may still coalesce on the leader's result
    /// without retaining it in the LRU).
    pub skipped_oversize_value: u64,
    pub entries: usize,
    pub resident_bytes: usize,
}

impl GrammarCachePoolStats {
    /// Total compiles bypassed from LRU storage for oversize keys or values.
    pub const fn skipped_oversize(&self) -> u64 {
        self.skipped_oversize_key
            .saturating_add(self.skipped_oversize_value)
    }
}

/// Lock-free production observability snapshot of all `GrammarCompiler` cache pools.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct GrammarCacheStats {
    pub request: GrammarCachePoolStats,
    pub text: GrammarCachePoolStats,
    pub validation_regex: GrammarCachePoolStats,
}

/// Assistant recipient framing and the registered tool recipient names.
pub struct RecipientEnvelope {
    pub syntax: crate::model::contract::ToolParserKind,
    pub start: crate::output::tagged::OutputStart,
    pub tools: Vec<String>,
}

/// Delimiters supplied by the same protocol that parses generated output.
pub struct OutputEnvelope {
    pub recipient: Option<RecipientEnvelope>,
    pub reasoning_end: Option<Cow<'static, str>>,
    pub tool: Option<(Cow<'static, str>, Cow<'static, str>)>,
    pub function: Option<(&'static str, &'static str)>,
    pub tool_ends_reasoning: bool,
    pub tool_body_start: bool,
    pub response: Option<(&'static str, &'static str)>,
    /// Optional protocol closure between the last output block and EOS.
    pub message_close: Option<&'static str>,
}

struct CheckpointTokenizer {
    tokenizer: Tokenizer,
    trie: TokTrie,
}

impl TokenizerEnv for CheckpointTokenizer {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(bytes, |text| {
            self.tokenizer
                .encode(text, false)
                .expect("validated byte-level checkpoint tokenizer failed to encode UTF-8")
                .get_ids()
                .to_vec()
        })
    }

    fn tokenize_is_canonical(&self) -> bool {
        // NFC normalization need not preserve grammar bytes. Masking uses the exact
        // byte trie; disabling token forcing prevents retokenization of those bytes.
        false
    }
}

/// Shared tokenizer and bounded grammar compiler; each request owns its parser.
pub struct GrammarCompiler {
    factory: ParserFactory,
    model_vocab: usize,
    tokenizer_vocab: usize,
    eos_ids: Arc<[u32]>,
    delimiters: Arc<[(u32, String)]>,
    special_tokens: Vec<(u32, String)>,
    request_cache: SingleFlightCache<Arc<RequestGrammar>>,
    text_cache: SingleFlightCache<Arc<Matcher>>,
    validation_regex_cache: SingleFlightCache<()>,
}

impl GrammarCompiler {
    /// `delimiters` are single-token output delimiters that grammars reference by
    /// token ID, so their text spelled in ordinary pieces never matches them. Their
    /// bytes remain ordinary text, which answers may contain.
    pub fn new(
        tokenizer: &Tokenizer,
        model_vocab: usize,
        eos_ids: &[u32],
        delimiters: &[(u32, String)],
    ) -> Result<Self> {
        if model_vocab == 0 || model_vocab > u32::MAX as usize {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar model vocabulary must fit a nonzero u32",
            ));
        }
        let json = tokenizer.to_string(false).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        let json: Value = serde_json::from_str(&json).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::caused_by(
                error.to_string(),
                error,
            )))
        })?;
        let has_byte_decoder = json["decoder"]["type"] == "ByteLevel"
            || (json["decoder"]["type"] == "Sequence"
                && json["decoder"]["decoders"]
                    .as_array()
                    .is_some_and(|decoders| decoders.iter().any(|d| d["type"] == "ByteFallback")));
        if !has_byte_decoder {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar requires a ByteLevel or ByteFallback checkpoint decoder",
            ));
        }
        let bytes = token_bytes_from_tokenizer_json(&json).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error.into_boxed_dyn_error(),
            )))
        })?;
        if bytes.len() > model_vocab || bytes.is_empty() || bytes.iter().any(Vec::is_empty) {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar tokenizer has missing IDs or exceeds the model vocabulary",
            ));
        }
        if delimiters.iter().any(|&(id, _)| id as usize >= bytes.len()) {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar delimiter token exceeds the tokenizer vocabulary",
            ));
        }
        if eos_ids.is_empty()
            || eos_ids.iter().enumerate().any(|(index, &id)| {
                id as usize >= bytes.len()
                    || eos_ids[..index].contains(&id)
                    || bytes[id as usize][0] != TokTrie::SPECIAL_TOKEN_MARKER
            })
        {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar EOS IDs must be distinct checkpoint special tokens",
            ));
        }
        let added = tokenizer.get_added_vocabulary();
        let special_tokens = added.get_vocab().iter()
            .filter(|(name, _)| added.is_special_token(name))
            .map(|(name, &id)| (id, name.clone()))
            .collect();
        let tokenizer_vocab = bytes.len();
        let trie = TokTrie::from(&TokRxInfo::new(tokenizer_vocab as u32, eos_ids[0]), &bytes)
            .with_eos_tokens(eos_ids);
        let mut tokenizer = tokenizer.clone();
        tokenizer.with_truncation(None).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error,
            )))
        })?;
        tokenizer.with_padding(None);
        let environment: TokEnv = Arc::new(CheckpointTokenizer { tokenizer, trie });
        let mut factory = ParserFactory::new_simple(&environment).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                error.to_string(),
                error.into_boxed_dyn_error(),
            )))
        })?;
        factory.quiet();
        *factory.limits_mut() = ParserLimits {
            max_grammar_size: 131_072,
            max_lexer_states: 32_768,
            verbose_errors: false,
            ..ParserLimits::default()
        };
        Ok(Self {
            factory,
            model_vocab,
            tokenizer_vocab,
            special_tokens,
            eos_ids: eos_ids.into(),
            delimiters: delimiters.into(),
            request_cache: SingleFlightCache::new(
                REQUEST_GRAMMAR_CACHE_CAP,
                MAX_REQUEST_CACHE_BYTES,
            ),
            text_cache: SingleFlightCache::new(TEXT_GRAMMAR_CACHE_CAP, MAX_TEXT_CACHE_BYTES),
            validation_regex_cache: SingleFlightCache::new(
                VALIDATION_REGEX_CACHE_CAP,
                MAX_VALIDATION_REGEX_CACHE_BYTES,
            ),
        })
    }

    /// The delimiters these grammars reference as tokens, which output parsers gate on.
    pub fn delimiters(&self) -> &[(u32, String)] {
        &self.delimiters
    }

    #[cfg(feature = "server")]
    pub(crate) fn tok_env(&self) -> TokEnv {
        self.factory.tok_env().clone()
    }

    /// Compile supported JSON-schema assertions strictly; external references and
    /// compiler option extensions are rejected before compilation.
    pub fn compile_json_schema(&self, schema: &Value) -> Result<RequestGrammar> {
        self.compile_json_schema_in(schema, None)
    }

    pub(crate) fn compile_json_schema_in(
        &self,
        schema: &Value,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        let byte_len = json_value_byte_len(schema)?;
        if byte_len > MAX_GRAMMAR_BYTES {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!("JSON schema exceeds {MAX_GRAMMAR_BYTES} bytes"),
            ));
        }
        validate_schema_nodes(schema, "$", 0, &mut 0)?;
        let no_envelope = match envelope {
            None => true,
            Some(env) => {
                env.recipient.is_none()
                    && env.reasoning_end.is_none()
                    && env.tool.is_none()
                    && env.response.is_none()
                    && env.message_close.is_none()
                    && !env.tool_body_start
            }
        };
        if no_envelope {
            return self.compile_json_schema_direct(schema);
        }
        self.compile_envelope(TopLevelGrammar::from_json_schema(schema.clone()), envelope)
    }

    /// Compile the llguidance Lark dialect. Embedded JSON and compiler directives
    /// use separate APIs so they cannot override strict JSON-schema validation.
    pub fn compile_lark(&self, grammar: &str) -> Result<RequestGrammar> {
        self.compile_lark_in(grammar, None)
    }

    pub(crate) fn compile_lark_in(
        &self,
        grammar: &str,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        validate_lark(grammar)?;
        self.compile_envelope(TopLevelGrammar::from_lark(grammar.to_owned()), envelope)
    }

    fn compile_envelope(
        &self,
        mut grammar: TopLevelGrammar,
        envelope: Option<&OutputEnvelope>,
    ) -> Result<RequestGrammar> {
        let Some(envelope) = envelope else {
            return self.compile(grammar);
        };
        if let Some(recipient) = &envelope.recipient {
            return if recipient.syntax == crate::model::contract::ToolParserKind::TmlJson {
                self.compile_content_headers(grammar, recipient)
            } else {
                self.compile_recipient(grammar, recipient)
            };
        }
        if envelope.reasoning_end.is_none()
            && envelope.tool.is_none()
            && envelope.response.is_none()
            && envelope.message_close.is_none()
            && !envelope.tool_body_start
        {
            return self.compile(grammar);
        }
        let mut rules = String::from("ws: /[ \\t\\r\\n]*/\n");
        if let Some((open, close)) = envelope.response {
            rules.push_str(&format!(
                "wrapped_answer: {} @answer {}\nempty_answer: {} {}\n",
                self.marker(open),
                self.marker(close),
                self.marker(open),
                self.marker(close)
            ));
        } else {
            rules.push_str("wrapped_answer: @answer\n");
        }
        let branches = if let Some((open, close)) = envelope.tool.as_ref() {
            if let Some((function_open, function_close)) = envelope.function {
                rules.push_str(&format!(
                    "tool_after_open: ws {} tool_body (ws {})?\ntool: {} tool_after_open | tool_after_open\n",
                    self.marker(function_open), self.marker(close), self.compound_marker(open)
                ));
                rules.push_str(&self.region("tool_body", function_close));
            } else {
                rules.push_str(&format!(
                    "tool_after_open: tool_body\ntool: {} tool_after_open\n",
                    self.compound_marker(open)
                ));
                rules.push_str(&self.region("tool_body", close));
            }
            rules.push_str(
                "tools_suffix: (ws tool)* (ws wrapped_answer)?\ntools: tool tools_suffix\n",
            );
            if envelope.response.is_some() {
                "(wrapped_answer (ws tool)* | empty_answer ws tools)"
            } else {
                "(wrapped_answer | tools)"
            }
        } else {
            "wrapped_answer"
        };
        let ending = envelope.message_close.map_or_else(
            || "ws".to_owned(),
            |close| format!("ws ({})?", self.compound_marker(close)),
        );
        if envelope.tool_body_start {
            if envelope.tool.is_none() {
                return Err("tool-body output start requires tool syntax".into());
            }
            rules.push_str(&format!("start: tool_after_open tools_suffix {ending}\n"));
        } else if let Some(end) = envelope.reasoning_end.as_deref() {
            if let Some((open, _)) = envelope
                .tool
                .as_ref()
                .filter(|_| envelope.tool_ends_reasoning)
            {
                let open = open.as_ref();
                rules.push_str(&self.delimited_region("reasoning_done", end, &[end, open]));
                rules.push_str(&self.delimited_region("reasoning_tool", open, &[end, open]));
                // Only the outer tool opener implicitly ends reasoning.
                rules.push_str(&format!(
                    "start: (reasoning_done ws {branches} | reasoning_tool tool_after_open tools_suffix) {ending}\n",
                ));
            } else {
                rules.push_str(&self.region("reasoning", end));
                rules.push_str(&format!("start: reasoning ws {branches} {ending}\n"));
            }
        } else {
            rules.push_str(&format!("start: ws {branches} {ending}\n"));
        }
        grammar.grammars[0].name = Some("answer".into());
        grammar
            .grammars
            .insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn compile_recipient(&self, mut grammar: TopLevelGrammar, envelope: &RecipientEnvelope) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let mut rules = String::new();
        let marker = |text: &str| self.marker(text);
        let message = marker("<|message|>");
        let resume = format!("{} {} {}", marker("<|eom|>"), marker("<|start|>"), marker("assistant"));
        rules.push_str(&format!("resume: {resume}\n"));
        rules.push_str(&self.region("reasoning_body", "<|eom|>"));
        rules.push_str(&self.region("commentary_body", "<|eom|>"));
        let restart = format!("{} {}", marker("<|start|>"), marker("assistant"));
        rules.push_str(&format!(
            "reasoning: {} {message} reasoning_body {restart}\ncommentary: {} {message} commentary_body {restart}\nanswer: {} {message} @answer\n",
            marker(" to=self"), marker(" to=commentary"), marker(" to=user")));
        let mut ending = "answer".to_owned();
        if !envelope.tools.is_empty() {
            rules.push_str("ws: /[ \\t\\r\\n]*/\n");
            rules.push_str(&self.region("parameters", "</atem:invoke>"));
            let open = marker("<atem:function_calls>");
            let close = marker("</atem:function_calls>");
            let mut names = Vec::new();
            let mut invocations = Vec::new();
            for (index, name) in envelope.tools.iter().enumerate() {
                let attr = name.replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;");
                let invoke = marker(&format!("<atem:invoke name=\"{attr}\">"));
                rules.push_str(&format!("invoke_{index}: {invoke} parameters\nnamed_tool_{index}: {} {message} {open} ws invoke_{index} ws {close}\n", marker(&format!(" to={name}"))));
                names.push(format!("named_tool_{index}"));
                invocations.push(format!("invoke_{index}"));
            }
            rules.push_str(&format!("invocation: {}\ntool_body: {open} ws invocation ws {close}\ntool: {} | {} {message} tool_body\n", invocations.join(" | "), names.join(" | "), marker(" to=tool")));
            rules.push_str("tools: tool (resume (reasoning | commentary)* tool)* (resume (reasoning | commentary)* answer)?\n");
            ending = "(answer | tools)".into();
        }
        rules.push_str(&format!("tail: (reasoning | commentary)* {ending}\n"));
        match envelope.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => rules.push_str(&format!("start: reasoning_body {restart} tail\n")),
            OutputStart::Content => rules.push_str("start: @answer\n"),
            OutputStart::ToolBody => {
                if envelope.tools.is_empty() { return Err("tool continuation requires registered tools".into()); }
                rules.push_str("start: tool_body (resume tail)?\n");
            }
        }
        grammar.grammars[0].name = Some("answer".into());
        grammar.grammars.insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn compile_content_headers(&self, mut grammar: TopLevelGrammar, envelope: &RecipientEnvelope) -> Result<RequestGrammar> {
        use crate::output::tagged::OutputStart;
        let restart = self.marker("<|message_model|>");
        let end = self.marker("<|end_message|>");
        let mut rules = self.region("thinking_body", "<|end_message|>");
        rules.push_str(&format!("thinking: {} thinking_body {restart}\nanswer: {} @answer {end}\n",
            self.marker("<|content_thinking|>"), self.marker("<|content_text|>")));
        grammar.grammars[0].name = Some("answer".into());
        let mut tools = vec![];
        for (index, name) in envelope.tools.iter().enumerate() {
            let mut payload = TopLevelGrammar::from_json_schema(serde_json::json!({
                "type":"object", "properties":{"name":{"const":name},"args":{"type":"object"}},
                "required":["name","args"], "additionalProperties":false,
            })).grammars.remove(0);
            payload.name = Some(format!("payload_{index}"));
            grammar.grammars.push(payload);
            rules.push_str(&format!("tool_{index}: {} {} @payload_{index} {end}\n",
                self.marker(name), self.marker("<|content_invoke_tool_json|>")));
            tools.push(format!("tool_{index}"));
        }
        let ending = if tools.is_empty() { "answer" } else {
            rules.push_str(&format!("tool: {}\ntools: tool ({restart} thinking* tool)* ({restart} thinking* answer)?\n", tools.join(" | ")));
            "(answer | tools)"
        };
        rules.push_str(&format!("tail: thinking* {ending}\n"));
        match envelope.start {
            OutputStart::RecipientHeader => rules.push_str("start: tail\n"),
            OutputStart::RecipientFrame => rules.push_str(&format!("start: {restart} tail\n")),
            OutputStart::Reasoning => rules.push_str(&format!("start: thinking_body {restart} tail\n")),
            OutputStart::Content => rules.push_str(&format!("start: @answer {end}\n")),
            OutputStart::ToolBody => return Err("structured output cannot continue a TML tool body".into()),
        }
        grammar.grammars.insert(0, GrammarWithLexer::from_lark(rules));
        self.compile(grammar)
    }

    fn marker(&self, text: &str) -> String {
        if text.is_empty() {
            String::new()
        } else {
            self.token_id(text).map_or_else(
                || serde_json::to_string(text).unwrap(),
                |id| format!("<[{id}]>"),
            )
        }
    }

    fn compound_marker(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        if let Some(id) = self.token_id(text) {
            return format!("<[{id}]>");
        }
        let mut rest = text;
        let mut pieces = Vec::new();
        while let Some((at, spelling, id)) = self.special_tokens.iter()
            .filter(|(_, spelling)| !spelling.is_empty())
            .filter_map(|(id, spelling)| rest.find(spelling).map(|at| (at, spelling.as_str(), *id)))
            .min_by_key(|(at, spelling, _)| (*at, std::cmp::Reverse(spelling.len())))
        {
            if at > 0 {
                pieces.push(serde_json::to_string(&rest[..at]).unwrap());
            }
            pieces.push(format!("<[{id}]>"));
            rest = &rest[at + spelling.len()..];
        }
        if !rest.is_empty() {
            pieces.push(serde_json::to_string(rest).unwrap());
        }
        pieces.join(" ")
    }

    /// The ID of a declared delimiter or special token, which grammars match only as
    /// that token.
    fn token_id(&self, text: &str) -> Option<u32> {
        self.delimiters
            .iter()
            .find(|(_, marker)| marker == text)
            .map(|&(id, _)| id)
            .or_else(|| self.factory.tok_env().tok_trie().get_special_token(text))
    }

    fn region(&self, name: &str, close: &str) -> String {
        if let Some(end) = self.token_id(close) {
            let specials: Vec<_> = self.special_tokens.iter()
                .filter(|(id, _)| *id != end && !self.eos_ids.contains(id))
                .map(|(id, _)| id.to_string())
                .collect();
            let body = if specials.is_empty() {
                "/(?s:.*)/".into()
            } else {
                format!("(/(?s:.+)/ | <[{}]>)*", specials.join(","))
            };
            format!("{name}: {body} <[{end}]>\n")
        } else if let Some((at, spelling, id)) = self.special_tokens.iter()
            .filter(|(id, spelling)| !spelling.is_empty() && !self.eos_ids.contains(id))
            .filter_map(|(id, spelling)| close.find(spelling)
                .filter(|&at| &close[..at] == "</" && at + spelling.len() < close.len())
                .map(|at| (at, spelling.as_str(), *id)))
            .min_by_key(|(at, spelling, _)| (*at, std::cmp::Reverse(spelling.len())))
        {
            let before = &close[..at];
            let after = &close[at + spelling.len()..];
            let specials = self.special_tokens.iter()
                .filter(|(id, _)| !self.eos_ids.contains(id))
                .map(|(id, _)| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let tail = format!("{}_TAIL", name.to_uppercase());
            format!("{tail}: (/[^<]+/ & ~({} /(?s:.*)/))\n{name}: (/[^<]+/ | \"<\" | <[{specials}]> | {} <[{id}]> {tail})* {} <[{id}]> {}\n", serde_json::to_string(after).unwrap(), serde_json::to_string(before).unwrap(), serde_json::to_string(before).unwrap(), serde_json::to_string(after).unwrap())
        } else {
            // Lazy suffixes consume the delimiter without token backtracking.
            format!(
                "{name}[suffix={}]: /(?s:.*)/\n",
                serde_json::to_string(close).unwrap()
            )
        }
    }

    fn delimited_region(&self, name: &str, close: &str, ends: &[&str]) -> String {
        let literals: Vec<_> = ends
            .iter()
            .filter(|end| self.token_id(end).is_none())
            .map(|end| serde_json::to_string(end).unwrap())
            .collect();
        let text = if literals.is_empty() {
            "/(?s:.*)/".to_owned()
        } else {
            format!(
                "(/(?s:.*)/ & ~(/(?s:.*)/ ({}) /(?s:.*)/))",
                literals.join(" | ")
            )
        };
        let excluded: Vec<_> = ends.iter().filter_map(|end| self.token_id(end)).collect();
        let specials: Vec<_> = self.special_tokens.iter()
            .filter(|(id, _)| !excluded.contains(id) && !self.eos_ids.contains(id))
            .map(|(id, _)| id.to_string())
            .collect();
        let terminal = format!("{}_TEXT", name.to_uppercase());
        let ending = if let Some(id) = self.token_id(close) {
            format!("{name}_end: {terminal} <[{id}]>\n")
        } else {
            format!(
                "{name}_end[suffix={}]: {terminal}\n",
                serde_json::to_string(close).unwrap()
            )
        };
        let prefix = if specials.is_empty() {
            String::new()
        } else {
            format!("({terminal} <[{}]>)* ", specials.join(","))
        };
        format!("{terminal}: {text}\n{ending}{name}: {prefix}{name}_end\n")
    }

    /// Compile a complete JSON byte language without sampling masks.
    pub(crate) fn compile_json_schema_text(&self, schema: &Value) -> Result<TextGrammar> {
        let template = with_serialized_key(&CanonicalSingleJsonSchema(schema), |key| {
            self.text_cache.get_or_compile_borrowed(key, |key_len| {
                let (compiled, value_bytes) = self.compile_text_grammar_uncached_with_bytes(
                    TopLevelGrammar::from_json_schema(schema.clone()),
                    "strict tool JSON schema",
                    key_len,
                )?;
                Ok((Arc::new(compiled.matcher), value_bytes))
            })
        })?;
        let matcher = Arc::try_unwrap(template).unwrap_or_else(|arc| arc.deep_clone());
        Ok(TextGrammar {
            matcher,
            description: "strict tool JSON schema",
        })
    }

    /// Compile a complete custom-tool input contract without sampling masks.
    pub(crate) fn compile_text(&self, syntax: &str, source: &str) -> Result<TextGrammar> {
        match syntax {
            "lark" => {
                validate_lark(source)?;
                let template = with_serialized_key(&CanonicalSingleLark(source), |key| {
                    self.text_cache.get_or_compile_borrowed(key, |key_len| {
                        let (compiled, value_bytes) = self.compile_text_grammar_uncached_with_bytes(
                            TopLevelGrammar::from_lark(source.to_owned()),
                            "custom tool grammar",
                            key_len,
                        )?;
                        Ok((Arc::new(compiled.matcher), value_bytes))
                    })
                })?;
                let matcher = Arc::try_unwrap(template).unwrap_or_else(|arc| arc.deep_clone());
                Ok(TextGrammar {
                    matcher,
                    description: "custom tool grammar",
                })
            }
            "regex" if !source.is_empty() && source.len() <= MAX_GRAMMAR_BYTES => {
                self.compile_text_grammar(TopLevelGrammar::from_regex(source), "custom tool grammar")
            }
            _ => Err(Error::admission(
                AdmissionError::Grammar,
                "custom tool format requires a bounded Lark or regex grammar",
            )),
        }
    }

    fn compile_text_grammar_uncached_with_bytes(
        &self,
        grammar: TopLevelGrammar,
        description: &'static str,
        key_len: usize,
    ) -> Result<(TextGrammar, usize)> {
        let parser = self.factory.create_parser(grammar).map_err(|e| {
            Error::admission(
                AdmissionError::Grammar,
                format!("invalid {description}: {e:#}"),
            )
        })?;
        let value_bytes = estimate_token_parser_bytes(&parser, key_len);
        let mut matcher = Matcher::new(Ok(parser));
        let warnings = matcher.grammar_warnings();
        if !warnings.is_empty() || matcher.is_error() {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!(
                    "invalid {description}: {}",
                    matcher.get_error().unwrap_or_else(|| warnings.join("; "))
                ),
            ));
        }
        Ok((
            TextGrammar {
                matcher,
                description,
            },
            value_bytes,
        ))
    }

    #[cfg(any(test, feature = "server"))]
    fn compile_text_grammar_uncached(
        &self,
        grammar: TopLevelGrammar,
        description: &'static str,
    ) -> Result<TextGrammar> {
        self.compile_text_grammar_uncached_with_bytes(grammar, description, 0)
            .map(|(compiled, _)| compiled)
    }

    /// Validate that `source` compiles as a bounded regex grammar without retaining a
    /// `Matcher` in the shared strict-tool `text_cache`, preventing one-off JSON Schema
    /// `pattern` checks from evicting hot strict-tool schemas or performing an unused clone.
    #[cfg(feature = "server")]
    pub(crate) fn validate_regex_pattern(&self, source: &str) -> Result<()> {
        if source.is_empty() || source.len() > MAX_GRAMMAR_BYTES {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "custom tool format requires a bounded Lark or regex grammar",
            ));
        }
        // `validation_regex_cache` is private to `validate_regex_pattern` and stores
        // only `()`, so the raw regex source bytes form an exact 1-to-1 cache key
        // with zero serialization or `TopLevelGrammar::from_regex` allocation on hits.
        // Note: key length (and therefore `resident_bytes` / eviction accounting) tracks
        // raw regex bytes rather than `CanonicalTopLevelGrammar`; if this pool is ever
        // shared with other grammar kinds, revert to canonical grammar keys.
        let key = BorrowedGrammarKey::from_slice(source.as_bytes());
        self.validation_regex_cache.get_or_compile_borrowed(key, |_| {
            let grammar = TopLevelGrammar::from_regex(source);
            let _ = self.compile_text_grammar_uncached(grammar, "custom tool grammar")?;
            Ok(((), 0))
        })
    }

    fn compile_text_grammar(
        &self,
        grammar: TopLevelGrammar,
        description: &'static str,
    ) -> Result<TextGrammar> {
        let template = with_serialized_key_with(
            grammar,
            |g, buf| serde_json::to_writer(buf, &CanonicalTopLevelGrammar(g)),
            |key, grammar| {
                self.text_cache.get_or_compile_borrowed(key, |key_len| {
                    let (compiled, value_bytes) = self.compile_text_grammar_uncached_with_bytes(
                        grammar,
                        description,
                        key_len,
                    )?;
                    Ok((Arc::new(compiled.matcher), value_bytes))
                })
            },
        )?;
        let matcher = Arc::try_unwrap(template).unwrap_or_else(|arc| arc.deep_clone());
        Ok(TextGrammar {
            matcher,
            description,
        })
    }

    fn compile_uncached_with_bytes(
        &self,
        grammar: TopLevelGrammar,
        key_len: usize,
    ) -> Result<(RequestGrammar, usize)> {
        let parser = self.factory.create_parser(grammar).map_err(|error| {
            Error::Admission(AdmissionError::Grammar(Failure::boxed(
                format!("invalid grammar: {error:#}"),
                error.into_boxed_dyn_error(),
            )))
        })?;
        let compiled_parser_bytes = estimate_token_parser_bytes(&parser, key_len);
        let mut matcher = Matcher::new(Ok(parser));
        let warnings = matcher.grammar_warnings();
        if !warnings.is_empty() {
            return Err(Error::admission(
                AdmissionError::Grammar,
                format!(
                    "grammar compilation warnings are rejected: {}",
                    warnings.join("; ")
                ),
            ));
        }
        let mut request = RequestGrammar {
            matcher,
            mask: vec![0; self.model_vocab.div_ceil(32)],
            tokenizer_vocab: self.tokenizer_vocab,
            eos_ids: self.eos_ids.clone(),
            accepting: false,
            stopped: false,
            mask_dirty: false,
            error: None,
            speculative_cache: None,
            #[cfg(test)]
            speculative_cache_hits: 0,
        };
        request.refresh_mask()?;
        let value_bytes = estimate_request_grammar_bytes(&request, compiled_parser_bytes);
        Ok((request, value_bytes))
    }

    #[cfg(test)]
    fn compile_uncached(&self, grammar: TopLevelGrammar) -> Result<RequestGrammar> {
        self.compile_uncached_with_bytes(grammar, 0)
            .map(|(request, _)| request)
    }

    fn compile_json_schema_direct(&self, schema: &Value) -> Result<RequestGrammar> {
        let template = with_serialized_key(&CanonicalSingleJsonSchema(schema), |key| {
            self.request_cache.get_or_compile_borrowed(key, |key_len| {
                let (request, value_bytes) = self.compile_uncached_with_bytes(
                    TopLevelGrammar::from_json_schema(schema.clone()),
                    key_len,
                )?;
                Ok((Arc::new(request), value_bytes))
            })
        })?;
        Ok(Arc::try_unwrap(template).unwrap_or_else(|arc| arc.deep_clone()))
    }

    fn compile(&self, grammar: TopLevelGrammar) -> Result<RequestGrammar> {
        let template = with_serialized_key_with(
            grammar,
            |g, buf| serde_json::to_writer(buf, &CanonicalTopLevelGrammar(g)),
            |key, grammar| {
                self.request_cache.get_or_compile_borrowed(key, |key_len| {
                    let (request, value_bytes) =
                        self.compile_uncached_with_bytes(grammar, key_len)?;
                    Ok((Arc::new(request), value_bytes))
                })
            },
        )?;
        Ok(Arc::try_unwrap(template).unwrap_or_else(|arc| arc.deep_clone()))
    }

    /// Lock-free production counters and resident byte footprint across all grammar cache pools.
    pub fn cache_stats(&self) -> GrammarCacheStats {
        GrammarCacheStats {
            request: self.request_cache.snapshot(),
            text: self.text_cache.snapshot(),
            validation_regex: self.validation_regex_cache.snapshot(),
        }
    }
}

fn validate_lark(grammar: &str) -> Result<()> {
    if grammar.is_empty() || grammar.len() > MAX_GRAMMAR_BYTES {
        return Err(Error::admission(
            AdmissionError::Grammar,
            format!("Lark grammar must contain 1..={MAX_GRAMMAR_BYTES} bytes"),
        ));
    }
    if grammar.contains("%json") || grammar.contains("%llguidance") {
        return Err(Error::admission(
            AdmissionError::Grammar,
            "Lark %json and %llguidance directives are unsupported; use the JSON-schema API for schemas",
        ));
    }
    Ok(())
}

pub(crate) struct TextGrammar {
    matcher: Matcher,
    description: &'static str,
}
impl TextGrammar {
    pub fn validate(&self, text: &str) -> Result<()> {
        let subject = match self.description {
            "custom tool grammar" => "custom tool input",
            "strict tool JSON schema" => "strict tool arguments",
            description => description,
        };
        let mut matcher = self.matcher.clone();
        let environment = matcher
            .tok_env()
            .map_err(|e| format!("{}: {e}", self.description))?;
        let trie = environment.tok_trie();
        // Greedy tokenization preserves the exact bytes, without checkpoint normalization.
        let tokens = trie.greedy_tokenize(text.as_bytes());
        if trie.decode_raw(&tokens) != text.as_bytes() {
            return Err(format!("{subject} cannot be represented by the tokenizer byte trie").into());
        }
        let consumed = matcher
            .try_consume_tokens(&tokens)
            .map_err(|e| format!("{subject} failed grammar validation: {e}"))?;
        if consumed != tokens.len()
            || !matcher.is_accepting().map_err(|e| format!("{subject} failed grammar validation: {e}"))?
        {
            return Err(format!("{subject} does not match its grammar").into());
        }
        Ok(())
    }
}

/// Reusable per-lane lookahead cache populated during `fill_packed_masks_active` so
/// subsequent single-threaded `RequestGrammar::advance(token)` commits on accepted
/// speculative drafts reuse the exact post-draft vocabulary bitmask and `is_accepting()`
/// state instead of repeating `llguidance`'s full-vocabulary trie walk.
struct SpeculativeMaskCache {
    tokens: Vec<u32>,
    cursor: usize,
    accepting: Vec<bool>,
    masks: Vec<i32>,
    mask_words: usize,
}

impl SpeculativeMaskCache {
    fn new() -> Self {
        Self {
            tokens: Vec::new(),
            cursor: 0,
            accepting: Vec::new(),
            masks: Vec::new(),
            mask_words: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.tokens.clear();
        self.cursor = 0;
        self.accepting.clear();
        self.masks.clear();
    }

    fn reset_for(&mut self, max_drafts: usize, mask_words: usize) {
        self.clear();
        self.mask_words = mask_words;
        self.tokens.reserve(max_drafts);
        self.accepting.reserve(max_drafts);
        self.masks.reserve(max_drafts.saturating_mul(mask_words));
    }

    #[inline]
    fn push(&mut self, token: u32, accepting: bool, mask: &[i32]) {
        debug_assert_eq!(mask.len(), self.mask_words);
        self.tokens.push(token);
        self.accepting.push(accepting);
        self.masks.extend_from_slice(mask);
    }

    #[inline]
    fn take_hit(&mut self, token: u32, mask_out: &mut [i32]) -> Option<bool> {
        if self.cursor < self.tokens.len()
            && self.tokens[self.cursor] == token
            && self.mask_words == mask_out.len()
        {
            let idx = self.cursor;
            let start = idx * self.mask_words;
            mask_out.copy_from_slice(&self.masks[start..start + self.mask_words]);
            let accepting = self.accepting[idx];
            self.cursor += 1;
            if self.cursor == self.tokens.len() {
                self.clear();
            }
            Some(accepting)
        } else {
            self.clear();
            None
        }
    }
}

/// Per-generation parser. Advance once per sampled completion before uploading
/// the following mask; prompt tokens and consumed pending tokens do not advance it.
pub struct RequestGrammar {
    matcher: Matcher,
    mask: Vec<i32>,
    tokenizer_vocab: usize,
    eos_ids: Arc<[u32]>,
    accepting: bool,
    stopped: bool,
    /// True after `try_advance_unmasked` consumed a token without recomputing `mask`.
    mask_dirty: bool,
    error: Option<Error>,
    speculative_cache: Option<Box<SpeculativeMaskCache>>,
    #[cfg(test)]
    speculative_cache_hits: usize,
}

impl RequestGrammar {
    #[inline]
    fn clear_speculative_cache(&mut self) {
        if let Some(cache) = self.speculative_cache.as_mut() {
            cache.clear();
        }
    }

    /// Creates an independent clone of this grammar parser and its current mask state.
    pub fn deep_clone(&self) -> Self {
        Self {
            matcher: self.matcher.deep_clone(),
            mask: self.mask.clone(),
            tokenizer_vocab: self.tokenizer_vocab,
            eos_ids: Arc::clone(&self.eos_ids),
            accepting: self.accepting,
            stopped: self.stopped,
            mask_dirty: self.mask_dirty,
            error: self.error.clone(),
            speculative_cache: None,
            #[cfg(test)]
            speculative_cache_hits: 0,
        }
    }

    /// Int32 words with token t stored in bit (t % 32) of word (t / 32).
    /// Padded model IDs and the mask of a stopped or failed parser are zero.
    pub fn mask(&self) -> &[i32] {
        debug_assert!(
            !self.mask_dirty,
            "sync_mask must run before reading a deferred grammar mask"
        );
        &self.mask
    }

    pub fn allows(&self, token: u32) -> bool {
        debug_assert!(
            !self.mask_dirty,
            "sync_mask must run before querying a deferred grammar mask"
        );
        (token as usize) < self.tokenizer_vocab
            && self.mask[token as usize / 32] as u32 & (1 << (token % 32)) != 0
    }

    pub fn is_accepting(&self) -> bool {
        self.accepting && self.error.is_none()
    }

    /// True after a permitted EOS token was consumed, not merely at a valid prefix.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Fill `out` (`width * words` int32 words, row-major `[position][word]`) with exact
    /// per-position vocabulary bitmasks for a split verification row given phase-1 `drafts`
    /// and the lane's `prefix_limit` (`1..=width`).
    ///
    /// Position `0` receives the current mask. For each subsequent position `j` (`1..prefix_limit`),
    /// a cloned matcher consumes `drafts[j - 1]`. If a draft is forbidden by the preceding
    /// position's mask, out of tokenizer range, or is a permitted EOS, position `j` and all
    /// trailing positions `j..width` are filled with all-ones (`-1i32`) so target-score masking
    /// never reads an all-zero tail row. `self` is left unmutated; `advance` runs only on
    /// committed verified tokens.
    pub fn fill_packed_masks(
        &mut self,
        drafts: &[i32],
        prefix_limit: usize,
        width: usize,
        words: usize,
        out: &mut [i32],
    ) -> Result<usize> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar already consumed EOS",
            ));
        }
        if width == 0 || words < self.mask.len() || out.len() != width.saturating_mul(words) {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "packed grammar mask slice does not match vocabulary geometry",
            ));
        }
        let valid_positions =
            self.fill_packed_masks_active(drafts, prefix_limit, width, words, out)?;
        if valid_positions < width {
            out[valid_positions * words..].fill(-1);
        }
        Ok(valid_positions)
    }

    /// Computes only the active prefix positions `0..valid_positions`
    /// (`1..=prefix_limit.min(width)`) into `out[..valid_positions * words]` without touching
    /// trailing neutral positions `valid_positions..width`.
    ///
    /// Callers pairing this with resident neutral-tail diffing avoid writing and uploading
    /// trailing all-ones (`-1i32`) words, and skip `matcher.deep_clone()` whenever draft 0 is
    /// already disallowed, out of range, or a permitted EOS.
    pub fn fill_packed_masks_active(
        &mut self,
        drafts: &[i32],
        prefix_limit: usize,
        width: usize,
        words: usize,
        out: &mut [i32],
    ) -> Result<usize> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar already consumed EOS",
            ));
        }
        let limit = prefix_limit.min(width).max(1);
        if width == 0
            || words < self.mask.len()
            || out.len() < limit.saturating_mul(words)
            || out.len() > width.saturating_mul(words)
        {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "packed grammar mask slice does not match vocabulary geometry",
            ));
        }
        if self.mask_dirty {
            self.sync_mask()?;
        }
        self.clear_speculative_cache();
        let mask_words = self.mask.len();
        out[..mask_words].copy_from_slice(&self.mask);
        out[mask_words..words].fill(0);

        let max_drafts = limit.saturating_sub(1).min(drafts.len());
        if max_drafts == 0 {
            return Ok(1);
        }

        // Fast-path: check draft 0 against position 0's mask and EOS set before paying for
        // `matcher.deep_clone()`.
        let first_raw = drafts[0];
        if first_raw < 0 || (first_raw as usize) >= self.tokenizer_vocab {
            return Ok(1);
        }
        let first_token = first_raw as u32;
        let first_word = out[first_token as usize / 32] as u32;
        if first_word & (1_u32 << (first_token % 32)) == 0 || self.eos_ids.contains(&first_token) {
            return Ok(1);
        }

        let mut probe = self.matcher.deep_clone();
        let cache = self
            .speculative_cache
            .get_or_insert_with(|| Box::new(SpeculativeMaskCache::new()));
        cache.reset_for(max_drafts, mask_words);
        let mut valid_positions = 1usize;
        let tail_bits = self.tokenizer_vocab % 32;
        let tail_mask = if tail_bits != 0 {
            ((1_u32 << tail_bits) - 1) as i32
        } else {
            -1
        };

        for step in 0..max_drafts {
            let token = if step == 0 {
                first_token
            } else {
                let raw = drafts[step];
                if raw < 0 || (raw as usize) >= self.tokenizer_vocab {
                    break;
                }
                let token = raw as u32;
                let prev_word = out[step * words + (token as usize / 32)] as u32;
                if prev_word & (1_u32 << (token % 32)) == 0 {
                    break;
                }
                if self.eos_ids.contains(&token) {
                    break;
                }
                token
            };
            if probe.consume_token(token).is_err() || !probe.stop_reason().is_ok() {
                break;
            }
            let Ok(accepting) = probe.is_accepting() else {
                break;
            };
            let Ok(allowed) = probe.compute_mask_or_eos() else {
                break;
            };
            let dst = &mut out[(step + 1) * words..(step + 2) * words];
            let allowed_words = allowed.as_slice();
            let copied = mask_words.min(allowed_words.len());
            for (destination, &word) in dst[..copied].iter_mut().zip(&allowed_words[..copied]) {
                *destination = word as i32;
            }
            dst[copied..words].fill(0);
            if tail_bits != 0 {
                dst[self.tokenizer_vocab / 32] &= tail_mask;
            }
            if !dst[..mask_words].iter().any(|&w| w != 0) {
                break;
            }
            cache.push(token, accepting, &dst[..mask_words]);
            valid_positions = step + 2;
        }
        Ok(valid_positions)
    }

    /// Recomputes the vocabulary mask when `try_advance_unmasked` deferred it.
    pub fn sync_mask(&mut self) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if !self.mask_dirty || self.stopped {
            return Ok(());
        }
        self.clear_speculative_cache();
        self.mask_dirty = false;
        self.refresh_mask()
    }

    /// Validates and consumes a token generated without device mask enforcement.
    /// Returns `Ok(false)` without modifying parser state when the token is
    /// forbidden; defers full vocabulary mask computation until `sync_mask`.
    pub fn try_advance_unmasked(&mut self, token: u32) -> Result<bool> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped || (token as usize) >= self.tokenizer_vocab {
            return Ok(false);
        }
        if self.eos_ids.contains(&token) {
            let accepting = match self.matcher.is_accepting() {
                Ok(value) => value,
                Err(error) => {
                    return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                        format!("grammar acceptance check failed: {error:#}"),
                        error.into_boxed_dyn_error(),
                    ))));
                }
            };
            if !accepting {
                return Ok(false);
            }
            self.stopped = true;
            self.accepting = true;
            self.mask.fill(0);
            self.mask_dirty = false;
            self.speculative_cache = None;
            return Ok(true);
        }
        let consumed = match self.matcher.try_consume_tokens(&[token]) {
            Ok(consumed) => consumed,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar advancement failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        if consumed == 0 {
            return Ok(false);
        }
        self.clear_speculative_cache();
        if !self.matcher.stop_reason().is_ok() {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("grammar stopped with {:?}", self.matcher.stop_reason()),
            ));
        }
        self.accepting = match self.matcher.is_accepting() {
            Ok(value) => value,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar acceptance check failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        self.mask_dirty = true;
        Ok(true)
    }

    pub fn advance(&mut self, token: u32) -> Result<()> {
        if let Some(error) = &self.error {
            return Err(error.clone());
        }
        if self.stopped {
            return Err(Error::admission(
                AdmissionError::Grammar,
                "grammar already consumed EOS",
            ));
        }
        if self.mask_dirty {
            self.sync_mask()?;
        }
        if !self.allows(token) {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("token {token} is forbidden by the grammar mask"),
            ));
        }
        if self.eos_ids.contains(&token) {
            if !self.accepting {
                return self.fail(Error::admission(
                    AdmissionError::Grammar,
                    "grammar EOS reached a non-accepting parser state",
                ));
            }
            self.stopped = true;
            self.mask.fill(0);
            self.mask_dirty = false;
            self.speculative_cache = None;
            return Ok(());
        }
        if let Err(error) = self.matcher.consume_token(token) {
            return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                format!("grammar advancement failed: {error:#}"),
                error.into_boxed_dyn_error(),
            ))));
        }
        if !self.matcher.stop_reason().is_ok() {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("grammar stopped with {:?}", self.matcher.stop_reason()),
            ));
        }
        if let Some(cache) = self.speculative_cache.as_mut()
            && let Some(accepting) = cache.take_hit(token, &mut self.mask)
        {
            self.accepting = accepting;
            self.mask_dirty = false;
            #[cfg(test)]
            {
                self.speculative_cache_hits += 1;
            }
            return Ok(());
        }
        self.refresh_mask()
    }

    fn refresh_mask(&mut self) -> Result<()> {
        if !self.refresh_mask_available()? {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                "grammar has no allowed checkpoint tokens",
            ));
        }
        Ok(())
    }

    fn refresh_mask_available(&mut self) -> Result<bool> {
        self.mask.fill(0);
        self.mask_dirty = false;
        if !self.matcher.stop_reason().is_ok() {
            return self.fail(Error::admission(
                AdmissionError::Grammar,
                format!("grammar stopped with {:?}", self.matcher.stop_reason()),
            ));
        }
        self.accepting = match self.matcher.is_accepting() {
            Ok(value) => value,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar acceptance check failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        let allowed = match self.matcher.compute_mask_or_eos() {
            Ok(mask) => mask,
            Err(error) => {
                return self.fail(Error::Admission(AdmissionError::Grammar(Failure::boxed(
                    format!("grammar mask computation failed: {error:#}"),
                    error.into_boxed_dyn_error(),
                ))));
            }
        };
        for (destination, &word) in self.mask.iter_mut().zip(allowed.as_slice()) {
            *destination = word as i32;
        }
        let tail = self.tokenizer_vocab % 32;
        if tail != 0 {
            self.mask[self.tokenizer_vocab / 32] &= ((1_u32 << tail) - 1) as i32;
        }
        Ok(self.mask.iter().any(|&word| word != 0))
    }

    fn fail<T>(&mut self, error: Error) -> Result<T> {
        self.mask.fill(0);
        self.accepting = false;
        self.mask_dirty = false;
        self.speculative_cache = None;
        self.error = Some(error.clone());
        Err(error)
    }
}

/// Safe 8-byte SWAR scan returning the index of the first byte in `bytes` that
/// requires JSON string escaping (`< 0x20`, `'"'`, or `'\\'`), or `None` when
/// the entire slice serializes verbatim inside quotes.
#[inline]
fn first_json_escape_byte(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = 0x2020_2020_2020_2020;
    const QUOTE: u64 = LO * (b'"' as u64);
    const SLASH: u64 = LO * (b'\\' as u64);

    let mut i = 0usize;
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let has_ctrl = word.wrapping_sub(CTRL) & !word & HI;
        let q = word ^ QUOTE;
        let has_quote = q.wrapping_sub(LO) & !q & HI;
        let s = word ^ SLASH;
        let has_slash = s.wrapping_sub(LO) & !s & HI;
        let hit = has_ctrl | has_quote | has_slash;
        if hit != 0 {
            return Some(i + ((hit.trailing_zeros() as usize) >> 3));
        }
        i += 8;
    }
    for &b in rem {
        if b < 0x20 || b == b'"' || b == b'\\' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Exact compact `serde_json::to_writer` serialized byte length of `schema`
/// without allocating or invoking the full serializer on strings and integers.
fn json_value_byte_len(schema: &Value) -> Result<usize> {
    #[inline]
    fn json_str_len(s: &str) -> usize {
        const ESCAPE_EXTRA: [u8; 256] = {
            let mut extra = [0u8; 256];
            let mut i = 0;
            while i < extra.len() {
                extra[i] = match i as u8 {
                    b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 1,
                    0x00..=0x1f => 5,
                    _ => 0,
                };
                i += 1;
            }
            extra
        };
        let bytes = s.as_bytes();
        let Some(first) = first_json_escape_byte(bytes) else {
            return bytes.len().saturating_add(2);
        };
        let mut extra = 0usize;
        for &b in &bytes[first..] {
            extra = extra.saturating_add(usize::from(ESCAPE_EXTRA[b as usize]));
        }
        bytes.len().saturating_add(2).saturating_add(extra)
    }

    fn value_len(value: &Value) -> Result<usize> {
        match value {
            Value::Null => Ok(4),
            Value::Bool(true) => Ok(4),
            Value::Bool(false) => Ok(5),
            Value::Number(n) => {
                if let Some(u) = n.as_u64() {
                    Ok(if u == 0 { 1 } else { u.ilog10() as usize + 1 })
                } else if let Some(i) = n.as_i64() {
                    Ok(2 + i.unsigned_abs().ilog10() as usize)
                } else {
                    struct ByteCounter(usize);
                    impl std::io::Write for ByteCounter {
                        #[inline]
                        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                            self.0 = self.0.saturating_add(buf.len());
                            Ok(buf.len())
                        }
                        #[inline]
                        fn flush(&mut self) -> std::io::Result<()> {
                            Ok(())
                        }
                    }
                    let mut counter = ByteCounter(0);
                    serde_json::to_writer(&mut counter, n).map_err(|error| {
                        Error::Admission(AdmissionError::Grammar(Failure::caused_by(
                            format!("failed to serialize JSON schema for size check: {error}"),
                            error,
                        )))
                    })?;
                    Ok(counter.0)
                }
            }
            Value::String(s) => Ok(json_str_len(s)),
            Value::Array(items) => {
                let mut total = 2usize.saturating_add(items.len().saturating_sub(1));
                for item in items {
                    total = total.saturating_add(value_len(item)?);
                }
                Ok(total)
            }
            Value::Object(map) => {
                let mut total = 2usize
                    .saturating_add(map.len().saturating_sub(1))
                    .saturating_add(map.len());
                for (k, v) in map {
                    total = total
                        .saturating_add(json_str_len(k))
                        .saturating_add(value_len(v)?);
                }
                Ok(total)
            }
        }
    }

    value_len(schema)
}

/// Zero-allocation stack-linked schema path; materialized into a `String` only
/// on the cold refusal path so valid schema checks perform zero heap allocations.
enum SchemaPath<'a> {
    Root(&'a str),
    Key(&'a SchemaPath<'a>, &'a str),
    Index(&'a SchemaPath<'a>, usize),
}

impl SchemaPath<'_> {
    #[cold]
    fn format_path(&self) -> String {
        use std::fmt::Write as _;
        enum Seg<'a> {
            Key(&'a str),
            Index(usize),
        }
        let mut segs = Vec::new();
        let mut cur = self;
        let root = loop {
            match *cur {
                SchemaPath::Root(r) => break r,
                SchemaPath::Key(parent, k) => {
                    segs.push(Seg::Key(k));
                    cur = parent;
                }
                SchemaPath::Index(parent, idx) => {
                    segs.push(Seg::Index(idx));
                    cur = parent;
                }
            }
        };
        let mut out = String::with_capacity(root.len() + segs.len() * 12);
        out.push_str(root);
        for seg in segs.into_iter().rev() {
            match seg {
                Seg::Key(k) => {
                    out.push('/');
                    out.push_str(k);
                }
                Seg::Index(idx) => {
                    let _ = write!(&mut out, "/{idx}");
                }
            }
        }
        out
    }
}

fn validate_schema_nodes(
    schema: &Value,
    path: &str,
    depth: usize,
    nodes: &mut usize,
) -> Result<()> {
    let root = SchemaPath::Root(path);
    validate_schema_nodes_inner(schema, &root, depth, nodes)
}

fn validate_schema_nodes_inner(
    schema: &Value,
    path: &SchemaPath<'_>,
    depth: usize,
    nodes: &mut usize,
) -> Result<()> {
    *nodes += 1;
    if depth > MAX_SCHEMA_DEPTH || *nodes > MAX_SCHEMA_NODES {
        return Err(Error::admission(
            AdmissionError::Grammar,
            "JSON schema exceeds the depth or node limit",
        ));
    }
    if schema.is_boolean() {
        return Ok(());
    }
    let object = schema.as_object().ok_or_else(|| {
        Error::admission(
            AdmissionError::Grammar,
            format!("schema {} must be an object or boolean", path.format_path()),
        )
    })?;
    for (key, value) in object {
        let key_path = SchemaPath::Key(path, key.as_str());
        match key.as_str() {
            "$ref" => {
                if !value
                    .as_str()
                    .is_some_and(|reference| reference.starts_with('#'))
                {
                    return Err(Error::admission(
                        AdmissionError::Grammar,
                        format!(
                            "schema {} must reference the same document",
                            key_path.format_path()
                        ),
                    ));
                }
            }
            "$defs" | "definitions" | "properties" | "patternProperties" => {
                let entries = value.as_object().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Grammar,
                        format!("schema {} must be an object", key_path.format_path()),
                    )
                })?;
                for (name, nested) in entries {
                    let child_path = SchemaPath::Key(&key_path, name.as_str());
                    validate_schema_nodes_inner(nested, &child_path, depth + 1, nodes)?;
                }
            }
            "anyOf" | "oneOf" | "allOf" | "prefixItems" => {
                let entries = value.as_array().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Grammar,
                        format!("schema {} must be an array", key_path.format_path()),
                    )
                })?;
                for (index, nested) in entries.iter().enumerate() {
                    let child_path = SchemaPath::Index(&key_path, index);
                    validate_schema_nodes_inner(nested, &child_path, depth + 1, nodes)?;
                }
            }
            "items" if value.is_array() => {
                for (index, nested) in value.as_array().unwrap().iter().enumerate() {
                    let child_path = SchemaPath::Index(&key_path, index);
                    validate_schema_nodes_inner(nested, &child_path, depth + 1, nodes)?;
                }
            }
            "items" | "additionalItems" | "additionalProperties" => {
                validate_schema_nodes_inner(value, &key_path, depth + 1, nodes)?;
            }
            "$anchor" | "$schema" | "$id" | "id" | "$comment" | "title" | "description"
            | "default" | "readOnly" | "writeOnly" | "examples" | "contentMediaType"
            | "contentEncoding" | "const" | "enum" | "type" | "minItems" | "maxItems"
            | "required" | "minProperties" | "maxProperties" | "minLength" | "maxLength"
            | "pattern" | "format" | "minimum" | "maximum" | "exclusiveMinimum"
            | "exclusiveMaximum" | "multipleOf" => {}
            _ => {
                return Err(Error::admission(
                    AdmissionError::Grammar,
                    format!("unsupported JSON-schema keyword {}", key_path.format_path()),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn byte_tokenizer() -> Tokenizer {
        byte_tokenizer_with(&[])
    }

    /// Adds non-special tokens from 258, as checkpoints declare reasoning delimiters.
    pub(crate) fn byte_tokenizer_with(added: &[&str]) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        let mut extra = 256;
        for byte in 0..=255_u32 {
            let mapped = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(mapped).unwrap().to_string(), json!(byte));
        }
        let mut added_tokens = vec![
            json!({"id":256,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
            json!({"id":257,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
        ];
        for (id, content) in (258..).zip(added) {
            added_tokens.push(json!({"id":id,"content":content,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}));
        }
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor": null,
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model": {"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":vocab,"merges":[]}
        });
        Tokenizer::from_bytes(tokenizer.to_string()).unwrap()
    }

    /// SentencePiece-style vocabulary: `<unk>` is 0, `<0xNN>` byte tokens are 1..=256.
    fn byte_fallback_tokenizer(decoders: Value) -> Tokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".to_string(), json!(0));
        for byte in 0..=255_u32 {
            vocab.insert(format!("<0x{byte:02X}>"), json!(byte + 1));
        }
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id":257,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":258,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {"type":"Sequence","decoders":decoders},
            "model": {"type":"BPE","dropout":null,"unk_token":"<unk>","continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":true,"byte_fallback":true,"vocab":vocab,"merges":[]}
        });
        Tokenizer::from_bytes(tokenizer.to_string()).unwrap()
    }

    fn accepts(compiler: &GrammarCompiler, schema: &Value, text: &str, eos: u32) -> bool {
        let mut request = compiler.compile_json_schema(schema).unwrap();
        for &token in text.as_bytes() {
            if request.advance(u32::from(token)).is_err() {
                return false;
            }
        }
        request.advance(eos).is_ok()
    }

    #[test]
    fn byte_fallback_decoder_compiles_byte_token_grammars() {
        let tokenizer = byte_fallback_tokenizer(json!([
            {"type":"Replace","pattern":{"String":"\u{2581}"},"content":" "},
            {"type":"ByteFallback"},
            {"type":"Fuse"}
        ]));
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[257, 258], &[]).unwrap();
        let schema = json!({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false});
        let advance_text = |text: &str| {
            let mut request = compiler.compile_json_schema(&schema).unwrap();
            for &byte in text.as_bytes() {
                if request.advance(u32::from(byte) + 1).is_err() {
                    return false;
                }
            }
            request.advance(258).is_ok()
        };
        assert!(advance_text(r#"{"ok":true}"#));
        assert!(!advance_text(r#"{"ok":1}"#));
    }

    #[test]
    fn decoder_without_byte_tokens_is_rejected() {
        let tokenizer = byte_fallback_tokenizer(json!([{"type":"Fuse"}]));
        assert!(GrammarCompiler::new(&tokenizer, 320, &[257, 258], &[]).is_err());
    }

    #[test]
    fn exact_mask_words_eos_and_padded_ids() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler.compile_lark(r"start: /[\x1f]/").unwrap();
        assert_eq!(request.mask().len(), 10);
        assert_eq!(request.mask()[0], i32::MIN);
        assert_eq!(request.mask().iter().filter(|&&word| word != 0).count(), 1);
        request.advance(31).unwrap();
        assert!(request.is_accepting());
        assert!(!request.is_stopped());
        assert!(request.allows(256) && request.allows(257));
        assert!((258..320).all(|id| !request.allows(id)));
        request.advance(257).unwrap();
        assert!(request.is_stopped());
        assert!(request.mask().iter().all(|&word| word == 0));
        assert!(request.advance(257).is_err());
    }

    #[test]
    fn output_envelope_constrains_only_the_answer() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"const":{"ok":true}});
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                recipient: None,
                reasoning_end: reasoning.then_some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: None,
                tool_ends_reasoning: false,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            for (text, expected) in [
                (r#"{"ok":true}"#, true),
                (r#"{"ok":false}"#, false),
                ("<tool_call>arbitrary arguments</tool_call>", true),
                (
                    "<tool_call>one</tool_call>\n<tool_call>two</tool_call>",
                    true,
                ),
                ("<tool_call>one</tool_call>\n{\"ok\":true}", true),
                ("<tool_call>one</tool_call>\n{\"ok\":false}", false),
                ("<tool_call>one</tool_call>junk", false),
                ("<tool_call>unterminated", false),
                ("plain text", false),
                ("", false),
            ] {
                let text = if reasoning {
                    format!("Think about {{nonsense}} and <tool_call> literally.</think>\n\n{text}")
                } else {
                    text.into()
                };
                let mut grammar = compiler
                    .compile_json_schema_in(&schema, Some(&envelope))
                    .unwrap();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|token| grammar.advance(token).is_ok());
                assert_eq!(accepted, expected, "{text}");
            }
        }
    }

    #[test]
    fn xtml_response_envelope_constrains_answers_and_allows_tool_calls() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                recipient: None,
                reasoning_end: reasoning.then_some("<|close|>think<|sep|><|open|>response<|sep|>".into()),
                tool: Some(("<|open|>tools<|sep|>".into(), "<|close|>tools<|sep|>".into())),
                function: None,
                tool_ends_reasoning: false,
                response: Some(("", "<|close|>response<|sep|>")),
                message_close: Some("<|close|>message<|sep|>"),
                tool_body_start: false,
            };
            for (body, expected) in [
                (r#"{"ok":true}<|close|>response<|sep|>"#, true),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|>"#,
                    true,
                ),
                (
                    r#"{"ok":false}<|close|>response<|sep|><|close|>message<|sep|>"#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message"#,
                    false,
                ),
                (r#"{"ok":true}<|close|>message<|sep|>"#, false),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|>junk"#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|><|close|>message<|sep|> "#,
                    false,
                ),
                (
                    r#"{"ok":true}<|close|>response<|sep|> <|close|>message<|sep|>"#,
                    true,
                ),
                (r#"{"ok":false}<|close|>response<|sep|>"#, false),
                (
                    "<|close|>response<|sep|><|open|>tools<|sep|>call<|close|>tools<|sep|>",
                    true,
                ),
                (
                    "<|close|>response<|sep|><|open|>tools<|sep|>call<|close|>tools<|sep|><|close|>message<|sep|>",
                    true,
                ),
                ("<|open|>tools<|sep|>call<|close|>tools<|sep|>", false),
                (r#"{"ok":true}"#, false),
            ] {
                let text = if reasoning {
                    format!(
                        "Consider.{}{}",
                        envelope.reasoning_end.as_deref().unwrap(),
                        body
                    )
                } else {
                    body.into()
                };
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let accepted = text
                    .bytes()
                    .map(u32::from)
                    .chain([256])
                    .all(|token| grammar.advance(token).is_ok());
                assert_eq!(accepted, expected, "{text}");
            }
        }
    }

    #[test]
    fn xtml_message_close_mask_matches_output_parser() {
        use crate::model::contract::{ToolParser, ToolParserKind};
        use crate::output::{
            Event, Input, OutputConfig, OutputPipeline, Termination,
            tagged::{OutputConfig as TaggedConfig, OutputStart},
        };

        let markers = ["<|open|>", "<|close|>", "<|sep|>"];
        let tokenizer = byte_tokenizer_with(&markers);
        let controls: Vec<_> = markers
            .iter()
            .map(|marker| (tokenizer.token_to_id(marker).unwrap(), (*marker).to_owned()))
            .collect();
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &controls).unwrap();
        let mut syntax = crate::model::testing::metadata().frontend;
        syntax.reasoning = None;
        syntax.tools = Some(ToolParser {
            kind: ToolParserKind::Xtml,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
        });
        for start in [OutputStart::Content, OutputStart::Reasoning] {
            for tools in [
                vec![],
                vec![json!({"type":"function","function":{"name":"lookup"}})],
            ] {
                let config = OutputConfig {
                    syntax: syntax.clone(),
                    control_tokens: controls.clone(),
                    content: TaggedConfig {
                        start,
                        structured: true,
                        tools,
                    },
                };
                let envelope = OutputPipeline::grammar_envelope(&config).unwrap();
                let mut parser = OutputPipeline::new(config);
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let prefix = if start == OutputStart::Reasoning {
                    "Plan.<|close|>think<|sep|><|open|>response<|sep|>"
                } else {
                    ""
                };
                let response = format!("{prefix}{{\"ok\":true}}<|close|>response<|sep|>");
                let mut content = String::new();
                for text in [response.as_str(), "<|close|>message<|sep|>"] {
                    for &token in tokenizer.encode(text, false).unwrap().get_ids() {
                        grammar.advance(token).unwrap();
                        parser.push(Input::Token(token)).unwrap();
                        let decoded = tokenizer.decode(&[token], false).unwrap();
                        for event in parser.push(Input::Text(&decoded)).unwrap() {
                            if let Event::Content(text) = event {
                                content.push_str(&text);
                            }
                        }
                    }
                    if text == response {
                        let close = tokenizer.token_to_id("<|close|>").unwrap();
                        assert_ne!(grammar.mask()[close as usize / 32] & (1 << (close % 32)), 0);
                    }
                }
                assert_eq!(content, r#"{"ok":true}"#);
                let allowed: Vec<_> = (0..320)
                    .filter(|id| grammar.mask()[id / 32] & (1 << (id % 32)) != 0)
                    .collect();
                assert_eq!(allowed, [256, 257]);
                grammar.advance(256).unwrap();
                assert!(parser.finish(Termination::Eos).unwrap().is_empty());
            }
        }
    }

    #[test]
    fn qwen_envelope_preserves_implicit_reasoning_and_function_boundaries() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let envelope = OutputEnvelope {
            recipient: None,
            reasoning_end: Some("</think>".into()),
            tool: Some(("<tool_call>".into(), "</tool_call>".into())),
            function: Some(("<function=", "</function>")),
            tool_ends_reasoning: true,
            response: None,
            message_close: None,
            tool_body_start: false,
        };
        for (text, accepted) in [
            ("thought</think>{\"ok\":true}", true),
            ("thought<tool_call><function=f></function>", true),
            (
                "thought<tool_call><function=f></function></tool_call>",
                true,
            ),
            ("thought</think><function=f></function>{\"ok\":true}", true),
            (
                "thought<tool_call><function=f></function><function=f></function>",
                true,
            ),
            (
                "thought<tool_call>literal</tool_call></think>{\"ok\":true}",
                false,
            ),
            ("thought</think>{\"ok\":false}", false),
            (
                "thought<tool_call><function=f></function>junk</tool_call>",
                false,
            ),
        ] {
            let mut grammar = compiler
                .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                .unwrap();
            let result = text
                .bytes()
                .map(u32::from)
                .chain([256])
                .all(|id| grammar.advance(id).is_ok());
            assert_eq!(result, accepted, "{text}");
        }
    }

    #[test]
    fn single_token_reasoning_delimiters_end_reasoning_only_as_tokens() {
        let tokenizer = byte_tokenizer_with(&["<think>", "</think>"]);
        let delimiters = [(258, "<think>".into()), (259, "</think>".into())];
        let compiler = GrammarCompiler::new(&tokenizer, 320, &[256, 257], &delimiters).unwrap();
        // \x01 and \x02 stand for the <think> and </think> tokens; other bytes are text.
        let ids = |text: &str| -> Vec<u32> {
            text.bytes()
                .map(|byte| match byte {
                    1 => 258,
                    2 => 259,
                    byte => u32::from(byte),
                })
                .collect()
        };
        for tool_ends_reasoning in [false, true] {
            let envelope = OutputEnvelope {
                recipient: None,
            reasoning_end: Some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: Some(("<function=", "</function>")),
                tool_ends_reasoning,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            for (text, accepted) in [
                ("Spell </think> and <think> here.\x02{\"ok\":true}", true),
                ("Spelled </think>{\"ok\":false}\x02{\"ok\":true}", true),
                ("plan\x01more\x02{\"ok\":true}", true),
                ("plan\x02{\"ok\":false}", false),
                ("plan</think>{\"ok\":true}", false),
            ] {
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"const":{"ok":true}}), Some(&envelope))
                    .unwrap();
                let result = ids(text)
                    .into_iter()
                    .chain([256])
                    .all(|id| grammar.advance(id).is_ok());
                assert_eq!(result, accepted, "{text:?} {tool_ends_reasoning}");
            }
            for (text, accepted) in [
                ("plan\x02\"\x01a\x02 </think>\"", true),
                ("plan\x02\"a\"\x02", false),
            ] {
                let mut grammar = compiler
                    .compile_json_schema_in(&json!({"type":"string"}), Some(&envelope))
                    .unwrap();
                let result = ids(text)
                    .into_iter()
                    .chain([256])
                    .all(|id| grammar.advance(id).is_ok());
                assert_eq!(result, accepted, "{text:?} {tool_ends_reasoning}");
            }
        }
    }

    #[test]
    #[ignore = "requires FLARE_TEST_SNAPSHOT with the Qwen tokenizer"]
    fn qwen_output_envelope_uses_checkpoint_token_bytes() {
        let path = std::path::PathBuf::from(std::env::var_os("FLARE_TEST_SNAPSHOT").unwrap());
        let tokenizer = Tokenizer::from_file(path.join("tokenizer.json")).unwrap();
        let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
        let think = tokenizer.token_to_id("<think>").unwrap();
        let end = tokenizer.token_to_id("</think>").unwrap();
        let delimiters = [(think, "<think>".into()), (end, "</think>".into())];
        let compiler = GrammarCompiler::new(&tokenizer, 248320, &[eos], &delimiters).unwrap();
        let encode = |text: &str| tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        // Spells reasoning delimiters in ordinary pieces.
        let spelled = |text: &str| -> Vec<u32> {
            let mut ids = Vec::new();
            let mut rest = text;
            while let Some(at) = ["<think>", "</think>"]
                .iter()
                .filter_map(|delimiter| rest.find(delimiter))
                .min()
            {
                ids.extend(encode(&rest[..at]));
                ids.extend(encode("<"));
                rest = &rest[at + 1..];
            }
            ids.extend(encode(rest));
            ids
        };
        let per_char = |text: &str| -> Vec<u32> {
            text.chars()
                .flat_map(|ch| encode(&ch.to_string()))
                .collect()
        };
        let schema = json!({"type":"object","properties":{"literal":{"type":"string"}},"required":["literal"],"additionalProperties":false});
        let literal = r#"{"literal":"<think>東京</think><tool_call>literal</tool_call>"}"#;
        for reasoning in [false, true] {
            let envelope = OutputEnvelope {
                recipient: None,
                reasoning_end: reasoning.then_some("</think>".into()),
                tool: Some(("<tool_call>".into(), "</tool_call>".into())),
                function: Some(("<function=", "</function>")),
                tool_ends_reasoning: true,
                response: None,
                message_close: None,
                tool_body_start: false,
            };
            let prefix = |pieces: &dyn Fn(&str) -> Vec<u32>| -> Vec<u32> {
                if reasoning {
                    [
                        pieces("Consider </think> first."),
                        vec![end],
                        pieces("\n\n"),
                    ]
                    .concat()
                } else {
                    Vec::new()
                }
            };
            let mut grammar = compiler
                .compile_json_schema_in(&schema, Some(&envelope))
                .unwrap();
            for token in [prefix(&spelled), encode(r#"{"literal":""#)].concat() {
                grammar.advance(token).unwrap();
            }
            assert!(grammar.allows(think) && grammar.allows(end));
            for text in [
                literal,
                "<tool_call><function=lookup><parameter=query>東京</parameter></function></tool_call>",
            ] {
                let canonical = [prefix(&spelled), spelled(text)].concat();
                let fragmented = [prefix(&per_char), per_char(text)].concat();
                let delimiter_tokens = [prefix(&spelled), encode(text)].concat();
                for tokens in [canonical, fragmented, delimiter_tokens] {
                    let mut grammar = compiler
                        .compile_json_schema_in(&schema, Some(&envelope))
                        .unwrap();
                    for &token in &tokens {
                        grammar.advance(token).unwrap();
                    }
                    grammar.advance(eos).unwrap();
                    assert!(grammar.is_stopped());
                }
            }
        }
    }

    #[test]
    fn custom_tool_grammars_validate_complete_exact_text_repeatedly() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (syntax, source) in [
            ("regex", "café[0-9]+"),
            ("lark", "start: \"café\" /[0-9]+/"),
        ] {
            let grammar = compiler.compile_text(syntax, source).unwrap();
            for _ in 0..2 {
                assert!(grammar.validate("café42").is_ok());
                for text in ["", "café", "cafe\u{301}42", "café42tail", "prefixcafé42"] {
                    assert!(grammar.validate(text).is_err(), "{syntax}: {text:?}");
                }
            }
        }
        assert!(
            compiler
                .compile_text("lark", "start: missing_rule")
                .is_err()
        );
        assert!(
            compiler
                .compile_text("lark", "%llguidance {}\nstart: /./")
                .is_err()
        );
        assert!(compiler.compile_text("regex", "(").is_err());
    }

    #[test]
    fn required_fields_enums_ranges_and_additional_properties() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"type":"object","properties":{
            "action":{"enum":["read","write"]},
            "count":{"type":"integer","minimum":1,"maximum":3}
        },"required":["action","count"],"additionalProperties":false});
        for text in [
            r#"{"action":"read","count":1}"#,
            r#"{"action":"write", "count":3}"#,
        ] {
            assert!(accepts(&compiler, &schema, text, 256), "{text}");
        }
        for text in [
            r#"{"action":"read"}"#,
            r#"{"action":"erase","count":1}"#,
            r#"{"action":"read","count":0}"#,
            r#"{"action":"read","count":4}"#,
            r#"{"action":"read","count":2,"extra":true}"#,
            r#"{"action":"read","count":"2"}"#,
        ] {
            assert!(!accepts(&compiler, &schema, text, 257), "{text}");
        }
    }

    #[test]
    fn local_references_arrays_unicode_and_nullable_values() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let schema = json!({"$defs":{"item":{"anyOf":[{"type":"null"},{"enum":["é","猫","😀"]}]}},
            "type":"array","items":{"$ref":"#/$defs/item"},"minItems":1,"maxItems":2});
        for text in [r#"[null]"#, r#"["é","猫"]"#, r#"["😀"]"#] {
            assert!(accepts(&compiler, &schema, text, 257), "{text}");
        }
        for text in ["[]", "[null,null,null]", "[false]", r#"["wrong"]"#] {
            assert!(!accepts(&compiler, &schema, text, 256), "{text}");
        }
    }

    #[test]
    fn parser_failure_preserves_typed_first_cause() {
        use std::error::Error as _;

        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler.compile_lark("start: \"a\"").unwrap();
        let original = request
            .fail::<()>(Error::Admission(AdmissionError::Grammar(
                Failure::caused_by(
                    "parser fixture failure",
                    std::io::Error::from_raw_os_error(5),
                ),
            )))
            .unwrap_err();
        let cached = request.advance(b'a' as u32).unwrap_err();
        assert!(matches!(
            cached,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(cached.to_string(), "parser fixture failure");
        assert!(std::ptr::eq(
            cached.source().unwrap(),
            original.source().unwrap()
        ));
        assert_eq!(
            cached
                .source()
                .unwrap()
                .downcast_ref::<std::io::Error>()
                .unwrap()
                .raw_os_error(),
            Some(5)
        );
        assert!(request.mask().iter().all(|&word| word == 0));
    }

    #[test]
    fn compiler_failure_retains_library_cause() {
        use std::error::Error as _;

        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let error = compiler.compile_lark("start: missing_rule").err().unwrap();
        assert!(matches!(
            error,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert!(error.source().is_some());
        let invalid = compiler.compile_lark("").err().unwrap();
        assert!(matches!(
            invalid,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert!(invalid.source().is_none());
    }

    #[test]
    fn masked_tokens_poison_parser_without_permissive_fallback() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let mut request = compiler
            .compile_json_schema(&json!({"const":true}))
            .unwrap();
        assert!(!request.allows(256));
        let error = request.advance(b'f' as u32).unwrap_err();
        assert!(matches!(
            error,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(
            error.to_string(),
            "token 102 is forbidden by the grammar mask"
        );
        let cached = request.advance(b't' as u32).unwrap_err();
        assert!(matches!(
            cached,
            Error::Admission(AdmissionError::Grammar(_))
        ));
        assert_eq!(cached.to_string(), error.to_string());
        assert!(request.mask().iter().all(|&word| word == 0));
        assert!(!request.is_accepting());
    }

    #[test]
    fn unsupported_invalid_and_external_schemas_fail_before_admission() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for schema in [
            json!({"type":"array","uniqueItems":true}),
            json!({"type":"integer","minimim":1}),
            json!({"properties":{"x":{"nullable":true}}}),
            json!({"type":"string","minLength":-1}),
            json!({"type":"string","format":"not-a-format"}),
            json!({"oneOf":[{"type":"integer"},{"type":"number"}]}),
            json!({"x-guidance":{"lenient":true},"uniqueItems":true}),
            json!({"$ref":"https://example.invalid/schema"}),
            json!({"$ref":"file:///etc/passwd"}),
            json!({"$ref":"#/$defs/missing"}),
            json!({"type":"integer","minimum":5,"maximum":1}),
            json!(false),
        ] {
            assert!(
                compiler.compile_json_schema(&schema).is_err(),
                "accepted {schema}"
            );
        }
        assert!(
            compiler
                .compile_lark("start: %json {\"x-guidance\":{\"lenient\":true}}")
                .is_err()
        );
        assert!(compiler.compile_lark("start: missing").is_err());
    }

    #[test]
    fn bounded_compilation_and_thread_ownership() {
        fn send_sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        send_sync::<GrammarCompiler>();
        send::<RequestGrammar>();
        let compiler =
            Arc::new(GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap());
        let mut schema = json!(true);
        for _ in 0..=MAX_SCHEMA_DEPTH {
            schema = json!({"type":"array","items":schema});
        }
        assert!(compiler.compile_json_schema(&schema).is_err());
        assert!(
            compiler
                .compile_lark(&" ".repeat(MAX_GRAMMAR_BYTES + 1))
                .is_err()
        );
        let compiler2 = compiler.clone();
        let mut request =
            std::thread::spawn(move || compiler2.compile_json_schema(&json!({"const":7})).unwrap())
                .join()
                .unwrap();
        request.advance(b'7' as u32).unwrap();
        request.advance(256).unwrap();
        assert!(request.is_stopped());
    }

    #[test]
    fn reject_tokenizer_or_eos_geometry_mismatch() {
        let tokenizer = byte_tokenizer();
        assert!(GrammarCompiler::new(&tokenizer, 257, &[256], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[256, 256], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[256, 319], &[]).is_err());
        assert!(GrammarCompiler::new(&tokenizer, 320, &[b'a' as u32], &[]).is_err());
    }

    #[test]
    #[ignore = "requires FLARE_CHECKPOINT pointing to the exact Qwen3.8 checkpoint"]
    fn checkpoint_mask_trace() {
        let snapshot = std::path::PathBuf::from(
            std::env::var_os("FLARE_CHECKPOINT").expect("FLARE_CHECKPOINT is required"),
        );
        let reference = check_checkpoint_masks(&snapshot, None);
        let trace_path = std::env::temp_dir().join(format!(
            "flare-grammar-{}-{}.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let traced = check_checkpoint_masks(&snapshot, Some(&trace_path));
        let saved: Value = serde_json::from_slice(&std::fs::read(&trace_path).unwrap()).unwrap();
        std::fs::remove_file(trace_path).unwrap();
        assert_eq!(reference, traced);
        assert_eq!(reference, saved);
    }

    fn check_checkpoint_masks(
        snapshot: &std::path::Path,
        trace_output: Option<&std::path::Path>,
    ) -> Value {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(snapshot.join("tokenizer.json")).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
        );
        let tokenizer = Tokenizer::from_bytes(&bytes).unwrap();
        let compiler = GrammarCompiler::new(&tokenizer, 248_320, &[248_046, 248_044], &[]).unwrap();
        assert_eq!(compiler.tokenizer_vocab, 248_077);
        let cases = [
            (
                "tool_arguments",
                json!({"type":"object","properties":{"path":{"const":"/tmp/猫.txt"},"lines":{"type":"integer","minimum":1,"maximum":3}},"required":["path","lines"],"additionalProperties":false}),
                r#"{"path":"/tmp/猫.txt","lines":2}"#,
            ),
            (
                "unicode_choices",
                json!({"type":"array","items":{"enum":["é","猫","😀"]},"minItems":1,"maxItems":3}),
                r#"["é","猫","😀"]"#,
            ),
        ];
        let mut traces = Vec::new();
        for (name, schema, text) in cases {
            for eos in [248_046, 248_044] {
                let mut request = compiler.compile_json_schema(&schema).unwrap();
                let tokens = tokenizer.encode(text, false).unwrap();
                let mut steps = Vec::new();
                for &token in tokens.get_ids().iter().chain([eos].iter()) {
                    assert!(request.allows(token), "{name}: forbidden token {token}");
                    assert!((248_077..248_320).all(|id| !request.allows(id)));
                    let words: Vec<u8> = request
                        .mask()
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    steps.push(json!({"token":token,"allowed_count":request.mask().iter().map(|word| word.count_ones()).sum::<u32>(),"mask_sha256":format!("{:x}",Sha256::digest(&words)),"accepting":request.is_accepting()}));
                    request.advance(token).unwrap();
                }
                assert!(request.is_stopped());
                assert_eq!(tokenizer.decode(tokens.get_ids(), false).unwrap(), text);
                traces
                    .push(json!({"name":name,"schema":schema,"text":text,"eos":eos,"steps":steps}));
            }
        }
        let tokenizer_json: Value = serde_json::from_slice(&bytes).unwrap();
        let token_bytes = token_bytes_from_tokenizer_json(&tokenizer_json).unwrap();
        for text in ["é猫😀", "e\u{301}猫😀"] {
            let grammar = format!("start: {}", serde_json::to_string(text).unwrap());
            let tokens: Vec<u32> = text
                .as_bytes()
                .iter()
                .map(|&byte| {
                    token_bytes
                        .iter()
                        .position(|value| value.as_slice() == [byte])
                        .unwrap() as u32
                })
                .chain([248_046])
                .collect();
            let mut request = compiler.compile_lark(&grammar).unwrap();
            let mut consumed = 0;
            let mut steps = Vec::new();
            for &token in &tokens {
                let remaining = &text.as_bytes()[consumed..];
                for id in 0..248_320 {
                    let expected = if id == 248_046 || id == 248_044 {
                        remaining.is_empty()
                    } else {
                        token_bytes
                            .get(id)
                            .is_some_and(|bytes| !bytes.is_empty() && remaining.starts_with(bytes))
                    };
                    assert_eq!(
                        request.allows(id as u32),
                        expected,
                        "literal {text:?}, consumed {consumed}, token {id}"
                    );
                }
                let words: Vec<u8> = request
                    .mask()
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                steps.push(json!({"token":token,"allowed_count":request.mask().iter().map(|word| word.count_ones()).sum::<u32>(),"mask_sha256":format!("{:x}",Sha256::digest(&words)),"accepting":request.is_accepting()}));
                request.advance(token).unwrap();
                if token != 248_046 {
                    consumed += token_bytes[token as usize].len();
                }
            }
            assert!(request.is_stopped());
            assert_eq!(
                tokenizer
                    .decode(&tokens[..tokens.len() - 1], false)
                    .unwrap(),
                text
            );
            traces.push(json!({"name":"literal_byte_boundaries","lark":grammar,"text":text,"eos":248046,"full_vocab_mask_equality":true,"steps":steps}));
        }
        let mut incomplete = compiler
            .compile_json_schema(&json!({"const":{"ok":true}}))
            .unwrap();
        assert!(incomplete.advance(248_046).is_err());
        let trace = json!({"model":"local-inference-lab/Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD","revision":"dc5b8ab2fa14bc4fecd6886273b7ebc6095662e2","llguidance":"1.9.1","tokenizers":"0.23.2","mask_words":7760,"tokenizer_vocab":248077,"model_vocab":248320,"traces":traces});
        if let Some(path) = trace_output {
            std::fs::write(path, serde_json::to_string_pretty(&trace).unwrap() + "\n").unwrap();
        }
        trace
    }

    #[test]
    fn prefixed_dsml_tool_body_preserves_json_and_lark_answer_constraints() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        for (open, close, separator) in [
            ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>", ""),
            ("<｜DSML｜ calls>", "</｜DSML｜ calls>", " "),
        ] {
            let envelope = OutputEnvelope {
                recipient: None,
                reasoning_end: None,
                tool: Some((open.into(), close.into())),
                function: None,
                tool_ends_reasoning: false,
                tool_body_start: true,
                response: None,
                message_close: None,
            };
            let body = format!(
                "\n<｜DSML｜{separator}invoke name=\"lookup\"></｜DSML｜{separator}invoke>{close}"
            );
            for lark in [false, true] {
                for (suffix, expected) in [
                    ("", true),
                    (" true", true),
                    (" false", false),
                    (" junk", false),
                ] {
                    let mut grammar = if lark {
                        compiler
                            .compile_lark_in("start: \"true\"", Some(&envelope))
                            .unwrap()
                    } else {
                        compiler
                            .compile_json_schema_in(&json!({"const": true}), Some(&envelope))
                            .unwrap()
                    };
                    let text = format!("{body}{suffix}");
                    let accepted = text
                        .bytes()
                        .map(u32::from)
                        .chain([256])
                        .all(|token| grammar.advance(token).is_ok());
                    assert_eq!(accepted, expected, "lark={lark}: {text}");
                }
            }
        }
    }

    #[test]
    fn unmasked_advancement_matches_masked_decisions_and_defers_mask_sync() {
        let mut tokenizer = byte_tokenizer();
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("</think>", true)])
            .unwrap();
        let think_end = tokenizer.token_to_id("</think>").unwrap();
        let tokenizer_vocab = tokenizer.get_vocab_size(true);
        let model_vocab = tokenizer_vocab + 32;
        let compiler =
            GrammarCompiler::new(&tokenizer, model_vocab, &[256, 257], &[(think_end, "</think>".into())])
                .unwrap();
        let envelope = OutputEnvelope {
            recipient: None,
            reasoning_end: Some("</think>".into()),
            tool: None,
            function: None,
            tool_ends_reasoning: false,
            tool_body_start: false,
            response: None,
            message_close: None,
        };
        let schema = json!({"const": {"ok": true}});
        let mut masked = compiler
            .compile_json_schema_in(&schema, Some(&envelope))
            .unwrap();
        let mut unmasked = compiler
            .compile_json_schema_in(&schema, Some(&envelope))
            .unwrap();

        // Reasoning tokens succeed without refreshing the mask.
        for &byte in b"step 1" {
            let token = u32::from(byte);
            assert!(unmasked.try_advance_unmasked(token).unwrap());
            masked.advance(token).unwrap();
            assert_eq!(unmasked.is_accepting(), masked.is_accepting());
        }
        // Forbidden tokens (premature EOS and padded out-of-vocab ID) return Ok(false)
        // without poisoning or mutating parser state.
        assert!(!unmasked.try_advance_unmasked(256).unwrap());
        assert!(!unmasked.try_advance_unmasked(257).unwrap());
        assert!(!unmasked.try_advance_unmasked(tokenizer_vocab as u32).unwrap());
        assert!(!unmasked.try_advance_unmasked((model_vocab - 1) as u32).unwrap());

        // Closing reasoning stays valid; syncing the deferred mask reproduces the exact
        // bitmask and accepting state of step-by-step masked advancement.
        assert!(unmasked.try_advance_unmasked(think_end).unwrap());
        masked.advance(think_end).unwrap();
        unmasked.sync_mask().unwrap();
        assert_eq!(unmasked.mask(), masked.mask());
        assert_eq!(unmasked.is_accepting(), masked.is_accepting());

        // Constrained continuation rejects invalid bytes and accepts the valid answer + EOS.
        assert!(!unmasked.allows(u32::from(b'x')));
        for &byte in br#"{"ok":true}"# {
            let token = u32::from(byte);
            unmasked.advance(token).unwrap();
            masked.advance(token).unwrap();
            assert_eq!(unmasked.mask(), masked.mask());
        }
        assert!(unmasked.is_accepting());
        assert!(unmasked.try_advance_unmasked(256).unwrap());
        masked.advance(256).unwrap();
        assert!(unmasked.is_stopped());
        assert!(!unmasked.try_advance_unmasked(u32::from(b'a')).unwrap());
    }

    #[test]
    fn fill_packed_masks_advances_valid_drafts_neutralizes_tail_and_leaves_matcher_unmutated() {
        let tokenizer = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 260, &[256], &[]).unwrap();
        let mut grammar = compiler
            .compile_json_schema(&json!({"const": {"ok": true}}))
            .unwrap();
        let mut reference = compiler
            .compile_json_schema(&json!({"const": {"ok": true}}))
            .unwrap();
        let words = 260usize.div_ceil(32);
        let width = 8usize;
        let before_mask = grammar.mask().to_vec();

        // Draft 0..=2 match `{"o`; draft 3 (`'x'`) is forbidden; drafts 4..=6 are tail noise.
        let drafts = [
            i32::from(b'{'),
            i32::from(b'"'),
            i32::from(b'o'),
            i32::from(b'x'),
            i32::from(b'k'),
            i32::from(b'"'),
            i32::from(b':'),
        ];
        let mut packed = vec![0i32; width * words];
        let valid_positions = grammar
            .fill_packed_masks(&drafts, width, width, words, &mut packed)
            .unwrap();
        assert_eq!(valid_positions, 4);
        assert_eq!(grammar.mask(), before_mask.as_slice());

        for pos in 0..4 {
            assert_eq!(
                &packed[pos * words..(pos + 1) * words],
                reference.mask(),
                "position {pos}"
            );
            if pos < 3 {
                reference.advance(drafts[pos] as u32).unwrap();
            }
        }
        let x = usize::from(b'x');
        assert_eq!((packed[3 * words + x / 32] as u32) & (1u32 << (x % 32)), 0);
        for pos in 4..width {
            assert!(
                packed[pos * words..(pos + 1) * words]
                    .iter()
                    .all(|&w| w == -1),
                "position {pos} must be neutral all-ones"
            );
        }

        // Prefix limit clamps advancement and neutralizes positions >= prefix_limit.
        let mut clamped = vec![0i32; width * words];
        let valid_clamped = grammar
            .fill_packed_masks(&drafts, 2, width, words, &mut clamped)
            .unwrap();
        assert_eq!(valid_clamped, 2);
        assert!(clamped[2 * words..].iter().all(|&w| w == -1));

        // Out-of-vocab draft immediately stops advancement and neutralizes tail.
        let oov_drafts = [i32::from(b'{'), 9999, i32::from(b'o')];
        let mut oov_packed = vec![0i32; width * words];
        let valid_oov = grammar
            .fill_packed_masks(&oov_drafts, width, width, words, &mut oov_packed)
            .unwrap();
        assert_eq!(valid_oov, 2);
        assert!(oov_packed[2 * words..].iter().all(|&w| w == -1));

        // Advance past the entire JSON object and verify EOS draft terminates advancing.
        for &byte in br#"{"ok":true}"# {
            grammar.advance(u32::from(byte)).unwrap();
        }
        assert!(grammar.is_accepting());
        let eos_drafts = [256i32, i32::from(b'a'), i32::from(b'b')];
        let mut eos_packed = vec![0i32; width * words];
        let valid_eos = grammar
            .fill_packed_masks(&eos_drafts, width, width, words, &mut eos_packed)
            .unwrap();
        assert_eq!(valid_eos, 1);
        assert_eq!(&eos_packed[..words], grammar.mask());
        assert!(eos_packed[words..].iter().all(|&w| w == -1));
    }

    #[test]
    fn compiled_grammar_lru_cache_hits_bit_exact_and_isolates_concurrent_requests() {
        let compiler =
            Arc::new(GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap());
        let schema = json!({
            "type": "object",
            "properties": {
                "action": {"enum": ["read", "write", "search"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 64},
                "path": {"type": "string", "minLength": 1, "maxLength": 32}
            },
            "required": ["action", "limit", "path"],
            "additionalProperties": false
        });

        // 1. Cold miss followed by warm hit yields bit-identical initial mask and
        //    identical token-by-token masks across full generation vs uncached compilation.
        let mut uncached = compiler
            .compile_uncached(TopLevelGrammar::from_json_schema(schema.clone()))
            .unwrap();
        let mut first = compiler.compile_json_schema(&schema).unwrap();
        let mut second = compiler.compile_json_schema(&schema).unwrap();
        let stats = compiler.cache_stats();
        assert_eq!((stats.request.hits, stats.request.misses), (1, 1));
        assert_eq!((stats.text.hits, stats.text.misses), (0, 0));
        assert_eq!(stats.request.entries, 1);
        assert!(
            stats.request.resident_bytes >= 320usize.div_ceil(32) * std::mem::size_of::<i32>(),
            "resident_bytes must include mask + matcher value estimate"
        );
        assert_eq!(first.mask(), uncached.mask());
        assert_eq!(second.mask(), uncached.mask());

        let valid_payload = br#"{"action":"search","limit":12,"path":"src/main.rs"}"#;
        for &byte in valid_payload {
            let tok = u32::from(byte);
            uncached.advance(tok).unwrap();
            first.advance(tok).unwrap();
            second.advance(tok).unwrap();
            assert_eq!(first.mask(), uncached.mask());
            assert_eq!(second.mask(), uncached.mask());
            assert_eq!(first.is_accepting(), uncached.is_accepting());
            assert_eq!(second.is_accepting(), uncached.is_accepting());
        }
        uncached.advance(256).unwrap();
        first.advance(256).unwrap();
        second.advance(256).unwrap();
        assert!(first.is_stopped() && second.is_stopped() && uncached.is_stopped());

        // 2. TextGrammar cache hits and preserves exact validation across repeated calls.
        let t1 = compiler.compile_json_schema_text(&schema).unwrap();
        let t2 = compiler.compile_json_schema_text(&schema).unwrap();
        let stats = compiler.cache_stats();
        assert_eq!(
            (
                stats.request.hits,
                stats.request.misses,
                stats.text.hits,
                stats.text.misses
            ),
            (1, 1, 1, 1)
        );
        assert!(t1.validate(std::str::from_utf8(valid_payload).unwrap()).is_ok());
        assert!(t2.validate(std::str::from_utf8(valid_payload).unwrap()).is_ok());
        assert!(t2.validate(r#"{"action":"delete","limit":1,"path":"x"}"#).is_err());

        // 3. Invalid grammars never poison or enter the cache.
        let bad_lark = "start: missing_symbol";
        assert!(compiler.compile_lark(bad_lark).is_err());
        assert!(compiler.compile_lark(bad_lark).is_err());
        let stats = compiler.cache_stats();
        assert_eq!(
            (
                stats.request.hits,
                stats.request.misses,
                stats.text.hits,
                stats.text.misses
            ),
            (1, 3, 1, 1)
        );

        // 4. Multi-threaded isolation: one thread intentionally poisons its RequestGrammar
        //    with a forbidden token while siblings advance cleanly through distinct paths.
        let mut handles = Vec::new();
        for tid in 0..8usize {
            let comp = Arc::clone(&compiler);
            let sch = schema.clone();
            handles.push(std::thread::spawn(move || {
                let mut g = comp.compile_json_schema(&sch).unwrap();
                if tid == 0 {
                    assert!(g.advance(b'[' as u32).is_err());
                    assert!(g.mask().iter().all(|&w| w == 0));
                    return;
                }
                let action = match tid % 3 {
                    0 => "read",
                    1 => "write",
                    _ => "search",
                };
                let body = format!(
                    r#"{{"action":"{action}","limit":{},"path":"f{tid}.rs"}}"#,
                    tid + 1
                );
                for &b in body.as_bytes() {
                    g.advance(u32::from(b)).unwrap();
                }
                g.advance(256).unwrap();
                assert!(g.is_stopped());

                let tg = comp.compile_json_schema_text(&sch).unwrap();
                assert!(tg.validate(&body).is_ok());
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        // Subsequent compile after thread 0 poisoned its clone must still succeed cleanly.
        let mut after = compiler.compile_json_schema(&schema).unwrap();
        assert_eq!(
            after.mask(),
            compiler
                .compile_uncached(TopLevelGrammar::from_json_schema(schema))
                .unwrap()
                .mask()
        );
        for &b in valid_payload {
            after.advance(u32::from(b)).unwrap();
        }
        after.advance(256).unwrap();
        assert!(after.is_stopped());
        let stats = compiler.cache_stats();
        assert_eq!(
            (
                stats.request.hits,
                stats.request.misses,
                stats.text.hits,
                stats.text.misses
            ),
            (10, 3, 8, 1)
        );
    }

    #[test]
    fn bounded_grammar_lru_evicts_least_recently_used_and_enforces_resident_byte_budget() {
        let mk_key = |tag: &str, pad: usize| GrammarCacheKey {
            hash: XxHash3_64::oneshot(tag.as_bytes()),
            bytes: Arc::from(format!("{tag}:{}", "x".repeat(pad)).into_bytes()),
        };

        // Entry-count LRU eviction: touching k1 promotes it ahead of k2.
        let mut lru = BoundedGrammarLru::new(2, 1024);
        let k1 = mk_key("k1", 4);
        let k2 = mk_key("k2", 4);
        let k3 = mk_key("k3", 4);
        assert_eq!(lru.insert(k1.clone(), 1usize, 0), InsertOutcome::Inserted { evicted: 0 });
        assert_eq!(lru.insert(k2.clone(), 2usize, 0), InsertOutcome::Inserted { evicted: 0 });
        assert_eq!(lru.get(&k1), Some(1));
        assert_eq!(lru.insert(k3.clone(), 3usize, 0), InsertOutcome::Inserted { evicted: 1 });
        assert_eq!(lru.get(&k1), Some(1), "MRU k1 must survive eviction");
        assert_eq!(lru.get(&k2), None, "LRU k2 must be evicted");
        assert_eq!(lru.get(&k3), Some(3));

        // Duplicate insert must not double-count resident_bytes.
        let before_bytes = lru.resident_bytes;
        assert_eq!(lru.insert(k3.clone(), 3usize, 0), InsertOutcome::Updated);
        assert_eq!(lru.resident_bytes, before_bytes);

        // Resident byte-budget eviction (key + value bytes) + oversized entry skip.
        let mut tight = BoundedGrammarLru::new(16, 100);
        let a = mk_key("a", 2); // 4 B key + 40 B value = 44 B
        let b = mk_key("b", 2); // 4 B key + 40 B value = 44 B (total 88 <= 100)
        let c = mk_key("c", 2); // 4 B key + 40 B value = 44 B (must evict a -> 88 <= 100)
        let huge_val = mk_key("hv", 2); // 5 B key + 120 B value = 125 > 100 -> skipped cleanly
        assert_eq!(tight.insert(a.clone(), 10usize, 40), InsertOutcome::Inserted { evicted: 0 });
        assert_eq!(tight.insert(b.clone(), 20usize, 40), InsertOutcome::Inserted { evicted: 0 });
        assert_eq!(tight.resident_bytes, 88);
        assert_eq!(tight.insert(c.clone(), 30usize, 40), InsertOutcome::Inserted { evicted: 1 });
        assert!(tight.resident_bytes <= 100);
        assert_eq!(tight.get(&a), None);
        assert_eq!(tight.get(&b), Some(20));
        assert_eq!(tight.get(&c), Some(30));
        let bytes_before_huge = tight.resident_bytes;
        assert_eq!(
            tight.insert(huge_val.clone(), 99usize, 120),
            InsertOutcome::SkippedOversize
        );
        assert_eq!(tight.get(&huge_val), None);
        assert_eq!(tight.resident_bytes, bytes_before_huge);

        // Oversized TopLevelGrammar key (> MAX_CACHED_GRAMMAR_KEY_BYTES) bypasses cache key.
        let huge_grammar =
            TopLevelGrammar::from_lark("a".repeat(MAX_CACHED_GRAMMAR_KEY_BYTES + 16));
        assert!(GrammarCacheKey::from_grammar(&huge_grammar).is_none());

        // SingleFlightCache must explicitly count both oversize entries and oversize (None) keys.
        let sf = Arc::new(SingleFlightCache::<Arc<u64>>::new(8, 64));
        let oversize_key = mk_key("oversize", 4); // 13 B key + 100 B value = 113 > 64
        let (ov_entered_tx, ov_entered_rx) = std::sync::mpsc::channel();
        let (ov_release_tx, ov_release_rx) = std::sync::mpsc::channel();
        let ov_leader = {
            let sf = Arc::clone(&sf);
            let key = oversize_key.clone();
            std::thread::spawn(move || {
                sf.get_or_compile(Some(key), || {
                    ov_entered_tx.send(()).unwrap();
                    ov_release_rx.recv().unwrap();
                    Ok((Arc::new(500u64), 100))
                })
                .unwrap()
            })
        };
        ov_entered_rx.recv().unwrap();
        let ov_follower = {
            let sf = Arc::clone(&sf);
            let key = oversize_key.clone();
            std::thread::spawn(move || {
                sf.get_or_compile(Some(key), || Ok((Arc::new(501u64), 100)))
                    .unwrap()
            })
        };
        sf.wait_for_parked_waiters(&oversize_key, 1);
        ov_release_tx.send(()).unwrap();
        assert_eq!(*ov_leader.join().unwrap(), 500);
        assert_eq!(*ov_follower.join().unwrap(), 500);
        let snap1 = sf.snapshot();
        assert_eq!(snap1.misses, 1);
        assert_eq!(snap1.coalesced, 1);
        assert_eq!(snap1.skipped_oversize_key, 0);
        assert_eq!(snap1.skipped_oversize_value, 1);
        assert_eq!(snap1.skipped_oversize(), 1);
        assert_eq!(snap1.entries, 0);
        assert_eq!(snap1.resident_bytes, 0);

        // Subsequent call misses again and increments `skipped_oversize_value` because entry was dropped.
        assert_eq!(
            *sf.get_or_compile(Some(oversize_key), || Ok((Arc::new(502u64), 100)))
                .unwrap(),
            502
        );
        // Oversized key (`None`) increments `skipped_oversize_key` independently of value budget.
        assert_eq!(
            *sf.get_or_compile(None, || Ok((Arc::new(503u64), 8)))
                .unwrap(),
            503
        );
        let snap2 = sf.snapshot();
        assert_eq!(snap2.misses, 3);
        assert_eq!(snap2.skipped_oversize_value, 2);
        assert_eq!(snap2.skipped_oversize_key, 1);
        assert_eq!(snap2.skipped_oversize(), 3);
        assert_eq!(snap2.entries, 0);
        assert_eq!(snap2.resident_bytes, 0);
    }

    #[test]
    fn single_flight_coalesces_concurrent_misses_and_recovers_on_error_or_panic() {
        // 1. Deterministic SingleFlightCache proof: 1 leader + 7 followers synchronized on
        //    channels/barriers -> exactly 1 compile, 7 coalesced waits, 0 cache errors.
        let cache = Arc::new(SingleFlightCache::<Arc<u64>>::new(16, 4096));
        let key = GrammarCacheKey {
            hash: XxHash3_64::oneshot(b"sf-key"),
            bytes: Arc::from(b"sf-key".as_slice()),
        };
        let compiles = Arc::new(AtomicU64::new(0));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        let leader = {
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let compiles = Arc::clone(&compiles);
            std::thread::spawn(move || {
                cache
                    .get_or_compile(Some(key), || {
                        compiles.fetch_add(1, Ordering::SeqCst);
                        entered_tx.send(()).unwrap();
                        release_rx.recv().unwrap();
                        Ok((Arc::new(42u64), 64))
                    })
                    .unwrap()
            })
        };
        // Wait until leader has registered `in_flight` and entered `compile`.
        entered_rx.recv().unwrap();

        let follower_started = Arc::new(std::sync::Barrier::new(8));
        let mut followers = Vec::new();
        for _ in 0..7 {
            let cache = Arc::clone(&cache);
            let key = key.clone();
            let compiles = Arc::clone(&compiles);
            let bar = Arc::clone(&follower_started);
            followers.push(std::thread::spawn(move || {
                bar.wait();
                cache
                    .get_or_compile(Some(key), || {
                        compiles.fetch_add(1, Ordering::SeqCst);
                        Ok((Arc::new(99u64), 64))
                    })
                    .unwrap()
            }));
        }
        follower_started.wait();
        // Deterministically wait until all 7 followers have entered `InFlightCompile::wait`
        // under `FlightOutcome::Pending` (zero sleep, zero runner-load flake).
        cache.wait_for_parked_waiters(&key, 7);
        release_tx.send(()).unwrap();

        assert_eq!(*leader.join().unwrap(), 42);
        for f in followers {
            assert_eq!(*f.join().unwrap(), 42);
        }
        assert_eq!(compiles.load(Ordering::SeqCst), 1);
        let snap = cache.snapshot();
        assert_eq!(snap.misses, 1);
        assert_eq!(snap.coalesced, 7, "all 7 parked followers must coalesce deterministically");
        assert_eq!(snap.hits, 0);
        assert_eq!(snap.skipped_oversize_key, 0);
        assert_eq!(snap.skipped_oversize_value, 0);
        assert_eq!(snap.skipped_oversize(), 0);
        assert_eq!(snap.entries, 1);
        assert_eq!(snap.resident_bytes, key.bytes.len() + 64);

        // 2. Leader error wakes followers cleanly and never caches the error.
        let err_key = GrammarCacheKey {
            hash: XxHash3_64::oneshot(b"sf-err"),
            bytes: Arc::from(b"sf-err".as_slice()),
        };
        let (e_tx, e_rx) = std::sync::mpsc::channel();
        let (er_tx, er_rx) = std::sync::mpsc::channel();
        let err_leader = {
            let cache = Arc::clone(&cache);
            let key = err_key.clone();
            std::thread::spawn(move || {
                cache.get_or_compile(Some(key), || {
                    e_tx.send(()).unwrap();
                    er_rx.recv().unwrap();
                    Err(Error::admission(AdmissionError::Grammar, "leader fail"))
                })
            })
        };
        e_rx.recv().unwrap();
        let err_follower = {
            let cache = Arc::clone(&cache);
            let key = err_key.clone();
            std::thread::spawn(move || {
                cache.get_or_compile(Some(key), || Ok((Arc::new(777u64), 32)))
            })
        };
        cache.wait_for_parked_waiters(&err_key, 1);
        er_tx.send(()).unwrap();
        assert!(err_leader.join().unwrap().is_err());
        assert_eq!(*err_follower.join().unwrap().unwrap(), 777);

        // 3. Leader panic releases in_flight via FlightCleanupGuard so followers never hang.
        let panic_key = GrammarCacheKey {
            hash: XxHash3_64::oneshot(b"sf-panic"),
            bytes: Arc::from(b"sf-panic".as_slice()),
        };
        let (p_tx, p_rx) = std::sync::mpsc::channel();
        let (pr_tx, pr_rx) = std::sync::mpsc::channel();
        let panic_leader = {
            let cache = Arc::clone(&cache);
            let key = panic_key.clone();
            std::thread::spawn(move || {
                cache.get_or_compile(Some(key), || {
                    p_tx.send(()).unwrap();
                    pr_rx.recv().unwrap();
                    panic!("synthetic compile panic");
                })
            })
        };
        p_rx.recv().unwrap();
        let panic_follower = {
            let cache = Arc::clone(&cache);
            let key = panic_key.clone();
            std::thread::spawn(move || {
                cache.get_or_compile(Some(key), || Ok((Arc::new(888u64), 32)))
            })
        };
        cache.wait_for_parked_waiters(&panic_key, 1);
        pr_tx.send(()).unwrap();
        assert!(panic_leader.join().is_err());
        assert_eq!(*panic_follower.join().unwrap().unwrap(), 888);

        // 4. End-to-end GrammarCompiler cold burst: 16 threads hit one cold schema simultaneously.
        let compiler =
            Arc::new(GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap());
        let schema = json!({
            "type": "object",
            "properties": {
                "cmd": {"enum": ["status", "diff", "log"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100}
            },
            "required": ["cmd", "limit"],
            "additionalProperties": false
        });
        let barrier = Arc::new(std::sync::Barrier::new(16));
        let mut threads = Vec::new();
        for _ in 0..16 {
            let comp = Arc::clone(&compiler);
            let sch = schema.clone();
            let bar = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                bar.wait();
                let mut g = comp.compile_json_schema(&sch).unwrap();
                for &b in br#"{"cmd":"diff","limit":5}"# {
                    g.advance(u32::from(b)).unwrap();
                }
                g.advance(256).unwrap();
                assert!(g.is_stopped());
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        let stats = compiler.cache_stats();
        assert_eq!(stats.request.misses, 1, "cold burst must compile exactly once");
        assert_eq!(stats.request.hits + stats.request.coalesced, 15);
    }

    #[test]
    fn canonical_schema_key_coalesces_reordered_keywords_and_preserves_property_order() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();

        // Reordered order-independent schema keywords (same `"properties"` declaration order).
        let schema_a: Value = serde_json::from_str(
            r#"{
                "type": "object",
                "required": ["a", "b"],
                "properties": {
                    "a": {"maximum": 10, "minimum": 1, "type": "integer"},
                    "b": {"minLength": 1, "type": "string", "maxLength": 16}
                },
                "additionalProperties": false
            }"#,
        )
        .unwrap();
        let schema_b: Value = serde_json::from_str(
            r#"{
                "additionalProperties": false,
                "properties": {
                    "a": {"type": "integer", "minimum": 1, "maximum": 10},
                    "b": {"type": "string", "maxLength": 16, "minLength": 1}
                },
                "required": ["a", "b"],
                "type": "object"
            }"#,
        )
        .unwrap();
        let key_a =
            GrammarCacheKey::from_grammar(&TopLevelGrammar::from_json_schema(schema_a.clone()))
                .unwrap();
        let key_b =
            GrammarCacheKey::from_grammar(&TopLevelGrammar::from_json_schema(schema_b.clone()))
                .unwrap();
        assert_eq!(key_a, key_b, "reordered schema keywords must share canonical key");
        assert_eq!(
            GrammarCacheKey::from_json_schema(&schema_a).unwrap(),
            key_a,
            "zero-clone borrowed JSON-schema key must match TopLevelGrammar key byte-for-byte"
        );

        let mut g_a = compiler.compile_json_schema(&schema_a).unwrap();
        let mut g_b = compiler.compile_json_schema(&schema_b).unwrap();
        assert_eq!(compiler.cache_stats().request.misses, 1);
        assert_eq!(compiler.cache_stats().request.hits, 1);
        assert_eq!(g_a.mask(), g_b.mask());

        // Reordered `"properties"` keys MUST NOT share a cache key because llguidance
        // enforces `"properties"` emission order via IndexMap.
        let schema_ba: Value = serde_json::from_str(
            r#"{
                "type": "object",
                "required": ["a", "b"],
                "properties": {
                    "b": {"type": "string", "minLength": 1, "maxLength": 16},
                    "a": {"type": "integer", "minimum": 1, "maximum": 10}
                },
                "additionalProperties": false
            }"#,
        )
        .unwrap();
        let key_ba =
            GrammarCacheKey::from_grammar(&TopLevelGrammar::from_json_schema(schema_ba.clone()))
                .unwrap();
        assert_ne!(
            key_a, key_ba,
            "reordered properties must produce distinct keys to preserve llguidance emission order"
        );
        let mut g_ba = compiler.compile_json_schema(&schema_ba).unwrap();
        assert_eq!(compiler.cache_stats().request.misses, 2);

        // Verify g_a / g_b accept `{"a":1,"b":"ok"}` and reject `{"b":"ok","a":1}`,
        // while g_ba accepts `{"b":"ok","a":1}` and rejects `{"a":1,"b":"ok"}`.
        let ab = br#"{"a":1,"b":"ok"}"#;
        let ba = br#"{"b":"ok","a":1}"#;
        assert!(ab.iter().all(|&c| g_a.advance(u32::from(c)).is_ok()) && g_a.advance(256).is_ok());
        assert!(ab.iter().all(|&c| g_b.advance(u32::from(c)).is_ok()) && g_b.advance(256).is_ok());
        assert!(ba.iter().all(|&c| g_ba.advance(u32::from(c)).is_ok()) && g_ba.advance(256).is_ok());

        let mut g_ab_reject = compiler.compile_json_schema(&schema_a).unwrap();
        assert!(!ba.iter().all(|&c| g_ab_reject.advance(u32::from(c)).is_ok()));
        let mut g_ba_reject = compiler.compile_json_schema(&schema_ba).unwrap();
        assert!(!ab.iter().all(|&c| g_ba_reject.advance(u32::from(c)).is_ok()));

        // Literal `const` object key order must also stay distinct.
        let const_ab: Value = serde_json::from_str(r#"{"const":{"a":1,"b":2}}"#).unwrap();
        let const_ba: Value = serde_json::from_str(r#"{"const":{"b":2,"a":1}}"#).unwrap();
        assert_ne!(
            GrammarCacheKey::from_grammar(&TopLevelGrammar::from_json_schema(const_ab)).unwrap(),
            GrammarCacheKey::from_grammar(&TopLevelGrammar::from_json_schema(const_ba)).unwrap()
        );
    }

    #[cfg(feature = "server")]
    #[test]
    fn validation_regex_cache_isolates_strict_pattern_checks_from_text_cache() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let hot_schema = json!({
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1}},
            "required": ["name"],
            "additionalProperties": false
        });
        let _ = compiler.compile_json_schema_text(&hot_schema).unwrap();
        assert_eq!(compiler.cache_stats().text.entries, 1);

        // Validate > TEXT_GRAMMAR_CACHE_CAP (512) distinct pattern regexes via the dedicated
        // validation_regex path (matching `strict.rs` schema pattern checking).
        let distinct = TEXT_GRAMMAR_CACHE_CAP + 40;
        for i in 0..distinct {
            let pat = format!("^tok_{i}_[a-z]+$");
            compiler.validate_regex_pattern(&pat).unwrap();
        }
        // Re-validate a recent pattern -> cache hit without recompiling.
        compiler
            .validate_regex_pattern(&format!("^tok_{}_[a-z]+$", distinct - 1))
            .unwrap();
        // Invalid regex must fail and never enter cache.
        assert!(compiler.validate_regex_pattern("[unclosed").is_err());

        // Hot strict-tool schema in `text_cache` must remain resident with zero evictions.
        let _ = compiler.compile_json_schema_text(&hot_schema).unwrap();
        let stats = compiler.cache_stats();
        assert_eq!(stats.text.evictions, 0);
        assert_eq!(stats.text.entries, 1);
        assert_eq!(stats.text.hits, 1);
        assert_eq!(stats.text.misses, 1);
        assert_eq!(stats.validation_regex.entries, VALIDATION_REGEX_CACHE_CAP);
        assert_eq!(
            stats.validation_regex.evictions,
            (distinct - VALIDATION_REGEX_CACHE_CAP) as u64
        );
        assert_eq!(stats.validation_regex.hits, 1);

        // End-to-end strict-tool admission check through `strict::validate_strict_tool_schema`:
        // patterns must route to `validation_regex_cache` (advancing `validation_regex.misses`
        // by +2) while `text_cache` records ONLY the strict tool schema itself (+1 entry, 0
        // pattern entries or evictions). Reverting `strict.rs:722` back to `compile_text`
        // would add +3 entries to `text_cache` and leave `validation_regex.misses` unchanged.
        let strict_pattern_schema = json!({
            "type": "object",
            "properties": {
                "ticket": {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{4}$"},
                "region": {"type": "string", "pattern": "^(us|eu|ap)-[a-z]{2}[0-9]$"}
            },
            "required": ["ticket", "region"],
            "additionalProperties": false
        });
        let before_strict = compiler.cache_stats();
        let tool_grammar = crate::grammar::strict::validate_strict_tool_schema(
            &compiler,
            "strict_pattern_tool",
            &strict_pattern_schema,
        )
        .unwrap();
        tool_grammar
            .validate(r#"{"ticket":"AB-1234","region":"us-ea1"}"#)
            .unwrap();
        let after_first_strict = compiler.cache_stats();
        assert_eq!(
            after_first_strict.validation_regex.misses,
            before_strict.validation_regex.misses + 2,
            "strict schema pattern checks must populate validation_regex_cache"
        );
        assert_eq!(
            after_first_strict.text.entries,
            before_strict.text.entries + 1,
            "text_cache must store only the compiled strict tool schema, not pattern regexes"
        );
        assert_eq!(after_first_strict.text.evictions, 0);

        // Second validation of the identical strict tool hits BOTH `validation_regex` (+2 hits)
        // and `text_cache` (+1 hit) with zero new misses.
        let _ = crate::grammar::strict::validate_strict_tool_schema(
            &compiler,
            "strict_pattern_tool",
            &strict_pattern_schema,
        )
        .unwrap();
        let after_second_strict = compiler.cache_stats();
        assert_eq!(
            after_second_strict.validation_regex.hits,
            after_first_strict.validation_regex.hits + 2
        );
        assert_eq!(
            after_second_strict.validation_regex.misses,
            after_first_strict.validation_regex.misses
        );
        assert_eq!(
            after_second_strict.text.hits,
            after_first_strict.text.hits + 1
        );
        assert_eq!(
            after_second_strict.text.misses,
            after_first_strict.text.misses
        );
    }

    #[test]
    fn estimate_token_parser_bytes_tracks_compiled_lexer_footprint() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();
        let simple_schema = json!({"type": "integer"});
        let complex_schema = json!({
            "type": "object",
            "properties": {
                "email": {"type": "string", "pattern": "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,8}$"},
                "uuid": {"type": "string", "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"},
                "semver": {"type": "string", "pattern": "^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?$"},
                "mode": {"enum": ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 999999}
            },
            "required": ["email", "uuid", "semver", "mode", "count"],
            "additionalProperties": false
        });
        let simple_key_len = GrammarCacheKey::from_json_schema(&simple_schema)
            .unwrap()
            .bytes
            .len();
        let complex_key_len = GrammarCacheKey::from_json_schema(&complex_schema)
            .unwrap()
            .bytes
            .len();

        let _ = compiler.compile_json_schema_text(&simple_schema).unwrap();
        let simple_bytes = compiler.cache_stats().text.resident_bytes;
        let _ = compiler.compile_json_schema_text(&complex_schema).unwrap();
        let total_bytes = compiler.cache_stats().text.resident_bytes;
        let complex_bytes = total_bytes - simple_bytes;

        assert!(
            simple_bytes > simple_key_len + MATCHER_BASE_ESTIMATE_BYTES,
            "fresh TextGrammar charge ({simple_bytes}) must include compiled TokenParser DFA/tables beyond base"
        );
        assert!(
            complex_bytes > simple_bytes,
            "complex multi-regex schema ({complex_bytes} B) must charge strictly more resident bytes than simple schema ({simple_bytes} B)"
        );
        assert!(
            complex_bytes > complex_key_len * 4 + MATCHER_BASE_ESTIMATE_BYTES,
            "complex regex DFA footprint ({complex_bytes} B) must exceed the old 16 KiB + 4*key_len floor ({} B)",
            complex_key_len * 4 + MATCHER_BASE_ESTIMATE_BYTES
        );
    }

    /// Parse `dep_name`'s declared version string from `[dependencies]` in a Cargo.toml,
    /// ignoring `#` comments outside quoted strings and tolerating arbitrary whitespace or
    /// inline-table key ordering.
    fn extract_cargo_dependency_version(cargo_toml: &str, dep_name: &str) -> Option<String> {
        fn strip_comment(line: &str) -> &str {
            let mut in_double = false;
            let mut in_single = false;
            let mut escaped = false;
            for (idx, ch) in line.char_indices() {
                if escaped {
                    escaped = false;
                    continue;
                }
                match ch {
                    '\\' if in_double => escaped = true,
                    '"' if !in_single => in_double = !in_double,
                    '\'' if !in_double => in_single = !in_single,
                    '#' if !in_double && !in_single => return &line[..idx],
                    _ => {}
                }
            }
            line
        }

        fn parse_quoted(raw: &str) -> Option<String> {
            let s = raw.trim();
            let quote = s.chars().next()?;
            if quote != '"' && quote != '\'' {
                return None;
            }
            let rest = &s[1..];
            let end = rest.find(quote)?;
            Some(rest[..end].to_owned())
        }

        let mut section = "";
        for raw_line in cargo_toml.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if let Some(header) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                section = header.trim();
                continue;
            }
            if section != "dependencies" {
                continue;
            }
            let Some((key, val)) = line.split_once('=') else {
                continue;
            };
            if key.trim() != dep_name {
                continue;
            }
            let val = val.trim();
            if let Some(ver) = parse_quoted(val) {
                return Some(ver);
            }
            if let Some(inner) = val.strip_prefix('{').and_then(|s| s.strip_suffix('}')) {
                for field in inner.split(',') {
                    if let Some((fk, fv)) = field.split_once('=')
                        && fk.trim() == "version"
                    {
                        return parse_quoted(fv);
                    }
                }
            }
        }
        None
    }

    #[test]
    fn order_sensitive_schema_applicators_match_pinned_llguidance_version() {
        // Verify the dependency parser rejects comments/wrong sections and accepts cosmetic
        // reformatting before checking the live `helios/Cargo.toml` pin.
        assert_eq!(
            extract_cargo_dependency_version(
                "# llguidance = \"=1.9.1\"\n[dev-dependencies]\nllguidance = \"=1.9.1\"\n[dependencies]\nllguidance={default-features=false,version=\"=1.9.1\"}\n",
                "llguidance",
            ).as_deref(),
            Some("=1.9.1")
        );
        assert_eq!(
            extract_cargo_dependency_version(
                "[dependencies]\n# llguidance = { version = \"=1.9.1\" }\n",
                "llguidance",
            ),
            None
        );

        // Pin `ORDER_SENSITIVE_SCHEMA_APPLICATORS` to the exact `llguidance` crate version in
        // `helios/Cargo.toml` so bumping `llguidance` forces re-auditing `in_place_applicator_kwds`.
        let cargo_toml = include_str!("../Cargo.toml");
        assert_eq!(
            extract_cargo_dependency_version(cargo_toml, "llguidance").as_deref(),
            Some("=1.9.1"),
            "llguidance version pin changed in helios/Cargo.toml; re-audit ORDER_SENSITIVE_SCHEMA_APPLICATORS against llguidance::json::schema::in_place_applicator_kwds"
        );

        // Every keyword in `ORDER_SENSITIVE_SCHEMA_APPLICATORS` must disable sibling key sorting.
        for &kw in ORDER_SENSITIVE_SCHEMA_APPLICATORS {
            let val = match kw {
                "const" => r#""x""#,
                "enum" => r#"["x","y"]"#,
                "allOf" | "anyOf" | "oneOf" => r#"[{"type":"string"}]"#,
                "$ref" => r##""#/$defs/t""##,
                other => panic!("unexpected applicator keyword {other}"),
            };
            let first: Value =
                serde_json::from_str(&format!(r#"{{"type":"string","{kw}":{val}}}"#)).unwrap();
            let second: Value =
                serde_json::from_str(&format!(r#"{{"{kw}":{val},"type":"string"}}"#)).unwrap();
            assert_ne!(
                GrammarCacheKey::from_json_schema(&first).unwrap(),
                GrammarCacheKey::from_json_schema(&second).unwrap(),
                "applicator keyword `{kw}` must preserve sibling key order"
            );
        }
    }

    #[test]
    fn canonical_schema_non_order_sensitive_permutations_compile_identical_llguidance_masks() {
        let compiler = GrammarCompiler::new(&byte_tokenizer(), 320, &[256, 257], &[]).unwrap();

        // Two semantically identical schemas whose non-order-sensitive keywords are permuted
        // at both the outer object and nested property levels (preserving `properties` order).
        let schema_a: Value = serde_json::from_str(
            r#"{
                "type": "object",
                "title": "ReadFile",
                "description": "Read lines from a file",
                "additionalProperties": false,
                "required": ["path", "limit"],
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 64, "pattern": "^[a-z0-9_/.-]+$"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500}
                }
            }"#,
        )
        .unwrap();
        let schema_b: Value = serde_json::from_str(
            r#"{
                "additionalProperties": false,
                "properties": {
                    "path": {"pattern": "^[a-z0-9_/.-]+$", "maxLength": 64, "type": "string", "minLength": 1},
                    "limit": {"maximum": 500, "minimum": 1, "type": "integer"}
                },
                "required": ["path", "limit"],
                "description": "Read lines from a file",
                "title": "ReadFile",
                "type": "object"
            }"#,
        )
        .unwrap();

        // 1. Canonical keys match -> second call hits request cache without recompiling.
        assert_eq!(
            GrammarCacheKey::from_json_schema(&schema_a).unwrap(),
            GrammarCacheKey::from_json_schema(&schema_b).unwrap()
        );
        let _ = compiler.compile_json_schema(&schema_a).unwrap();
        let _ = compiler.compile_json_schema(&schema_b).unwrap();
        let stats = compiler.cache_stats();
        assert_eq!(stats.request.misses, 1);
        assert_eq!(stats.request.hits, 1);

        // 2. Independently compile both schemas uncached through `llguidance` and assert
        //    bit-identical masks and acceptance/rejection at EVERY single token step across
        //    both independently compiled grammars (without going through the shared cache).
        let uncached_a = compiler
            .compile_uncached(TopLevelGrammar::from_json_schema(schema_a.clone()))
            .unwrap();
        let uncached_b = compiler
            .compile_uncached(TopLevelGrammar::from_json_schema(schema_b.clone()))
            .unwrap();
        assert_eq!(
            uncached_a.mask, uncached_b.mask,
            "permuted non-order-sensitive keywords must compile to bit-identical initial llguidance masks"
        );
        for (payload, expected) in [
            (r#"{"path":"src/main.rs","limit":25}"#, true),
            (r#"{"path":"bad path!","limit":25}"#, false),
            (r#"{"path":"src/main.rs","limit":0}"#, false),
            (r#"{"path":"src/main.rs","limit":25,"extra":1}"#, false),
            (r#"{"limit":25,"path":"src/main.rs"}"#, false),
        ] {
            let mut a = uncached_a.deep_clone();
            let mut b = uncached_b.deep_clone();
            let mut a_ok = true;
            let mut b_ok = true;
            for (step, &byte) in payload.as_bytes().iter().enumerate() {
                assert_eq!(
                    a.mask(),
                    b.mask(),
                    "independent masks diverged before byte {step} of {payload}"
                );
                assert_eq!(a.is_accepting(), b.is_accepting());
                let ra = a.advance(u32::from(byte)).is_ok();
                let rb = b.advance(u32::from(byte)).is_ok();
                assert_eq!(ra, rb, "independent advance diverged at byte {step} of {payload}");
                if !ra {
                    a_ok = false;
                    b_ok = false;
                    break;
                }
            }
            if a_ok {
                assert_eq!(a.mask(), b.mask(), "independent post-payload masks diverged for {payload}");
                assert_eq!(a.is_accepting(), b.is_accepting());
                a_ok = a.advance(256).is_ok();
                b_ok = b.advance(256).is_ok();
            }
            assert_eq!(a_ok, expected, "uncached_a mismatch on {payload}");
            assert_eq!(b_ok, expected, "uncached_b mismatch on {payload}");
            assert_eq!(
                accepts(&compiler, &schema_a, payload, 256),
                expected,
                "cached schema_a mismatch on {payload}"
            );
            assert_eq!(
                accepts(&compiler, &schema_b, payload, 256),
                expected,
                "cached schema_b mismatch on {payload}"
            );
        }
    }

    fn synthetic_129k_tokenizer() -> Tokenizer {
        let mut vocab = serde_json::Map::with_capacity(129_278);
        let mut extra = 256u32;
        for byte in 0..=255_u32 {
            let mapped = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(mapped).unwrap().to_string(), json!(byte));
        }
        for id in 256..129_278u32 {
            vocab.insert(format!("t{id}"), json!(id));
        }
        let added_tokens = vec![
            json!({"id":129_278,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
            json!({"id":129_279,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
        ];
        let tok_json = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor": null,
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model": {"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":vocab,"merges":[]}
        });
        Tokenizer::from_bytes(tok_json.to_string()).unwrap()
    }

    #[test]
    #[ignore = "CPU release measurement of 512 distinct strict-tool schemas on 129,280-vocab tokenizer (32 MiB vs 64 MiB)"]
    fn bench_grammar_text_cache_512_distinct_tools_129k_vocab() {
        let tokenizer = synthetic_129k_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 129_280, &[129_278, 129_279], &[]).unwrap();

        // Populate 512 distinct strict-tool schemas matching the 129k-vocab coding-agent profile,
        // comparing the exact byte-for-byte resident charges against the old 32 MiB budget.
        let mut old_budget_lru =
            BoundedGrammarLru::<usize>::new(TEXT_GRAMMAR_CACHE_CAP, 32 * 1024 * 1024);
        let mut old_budget_evictions = 0u64;
        let mut prev_resident_bytes = 0usize;
        for i in 0..TEXT_GRAMMAR_CACHE_CAP {
            let schema = json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 256},
                    "mode": {"enum": ["read", "edit", "search", "exec"]},
                    "start_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                    "tool_slot": {"const": i}
                },
                "required": ["path", "mode", "tool_slot"],
                "additionalProperties": false
            });
            let _ = compiler.compile_json_schema_text(&schema).unwrap();
            let key = GrammarCacheKey::from_json_schema(&schema).unwrap();
            let stats_now = compiler.cache_stats().text;
            let entry_bytes = stats_now.resident_bytes.saturating_sub(prev_resident_bytes);
            prev_resident_bytes = stats_now.resident_bytes;
            let value_bytes = entry_bytes.saturating_sub(key.bytes.len());
            if let InsertOutcome::Inserted { evicted } = old_budget_lru.insert(key, i, value_bytes)
            {
                old_budget_evictions += evicted;
            }
        }
        let stats = compiler.cache_stats().text;
        eprintln!(
            "BENCH_129K_512_TOOLS: entries={}/{} resident_bytes={} ({:.2} MiB, {:.1} KiB/tool) evictions={} skipped_key={} skipped_val={} | old_32MiB_entries={} old_32MiB_evictions={}",
            stats.entries,
            TEXT_GRAMMAR_CACHE_CAP,
            stats.resident_bytes,
            stats.resident_bytes as f64 / (1024.0 * 1024.0),
            stats.resident_bytes as f64 / (stats.entries.max(1) as f64 * 1024.0),
            stats.evictions,
            stats.skipped_oversize_key,
            stats.skipped_oversize_value,
            old_budget_lru.len(),
            old_budget_evictions,
        );
        assert!(
            old_budget_evictions > 0,
            "32 MiB budget must bind prematurely below 512 distinct tools on 129k vocab"
        );
        assert_eq!(
            stats.entries, TEXT_GRAMMAR_CACHE_CAP,
            "64 MiB MAX_TEXT_CACHE_BYTES must hold all 512 distinct tools without byte-budget eviction"
        );
        assert_eq!(stats.evictions, 0);
    }

    #[test]
    #[ignore = "CPU release microbenchmark for 129,280-vocab multi-tool GrammarCompiler LRU + single-flight cache"]
    fn bench_grammar_compiler_lru_129k_vocab_agent_tools() {
        // Build a synthetic 129,280-vocab ByteLevel tokenizer matching DeepSeek-V4.1-Flash's
        // vocabulary geometry (256 byte tokens + 129,022 subword tokens + 2 special EOS tokens).
        let mut vocab = serde_json::Map::with_capacity(129_278);
        let mut extra = 256u32;
        for byte in 0..=255_u32 {
            let mapped = if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                byte
            } else {
                extra += 1;
                extra - 1
            };
            vocab.insert(char::from_u32(mapped).unwrap().to_string(), json!(byte));
        }
        for id in 256..129_278u32 {
            vocab.insert(format!("t{id}"), json!(id));
        }
        let added_tokens = vec![
            json!({"id":129_278,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
            json!({"id":129_279,"content":"<end>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}),
        ];
        let tok_json = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "post_processor": null,
            "decoder": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
            "model": {"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"vocab":vocab,"merges":[]}
        });
        let tokenizer = Tokenizer::from_bytes(tok_json.to_string()).unwrap();
        let compiler =
            Arc::new(GrammarCompiler::new(&tokenizer, 129_280, &[129_278, 129_279], &[]).unwrap());

        // 11 realistic coding-agent tool schemas (matching real-01..82 Head #0 toolset count).
        let tool_schemas: Vec<Value> = (0..11)
            .map(|i| {
                json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1, "maxLength": 256},
                        "mode": {"enum": ["read", "edit", "search", "exec"]},
                        "start_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                        "end_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                        "query": {"type": "string", "maxLength": 512},
                        "tool_slot": {"const": i}
                    },
                    "required": ["path", "mode", "tool_slot"],
                    "additionalProperties": false
                })
            })
            .collect();

        let composite_schema = json!({
            "type": "object",
            "properties": {
                "thought": {"type": "string", "maxLength": 256},
                "tool": {"enum": ["read_file","edit_file","write_file","run_cmd","grep","find","git_status","git_diff","test","lint","web_search"]},
                "args": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "minLength": 1, "maxLength": 256},
                        "line": {"type": "integer", "minimum": 1, "maximum": 100000},
                        "pattern": {"type": "string", "maxLength": 256},
                        "recursive": {"type": "boolean"}
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            "required": ["tool", "args"],
            "additionalProperties": false
        });

        // Part A: Cold-start 16-thread thundering-herd burst (simulating C512/C1024/C2048 ramp).
        let burst_threads = 16usize;
        let cold_bar_uncached = Arc::new(std::sync::Barrier::new(burst_threads));
        let t_cold_u = std::time::Instant::now();
        let mut hu = Vec::new();
        for _ in 0..burst_threads {
            let comp = Arc::clone(&compiler);
            let tools = tool_schemas.clone();
            let composite = composite_schema.clone();
            let bar = Arc::clone(&cold_bar_uncached);
            hu.push(std::thread::spawn(move || {
                bar.wait();
                for s in &tools {
                    let g = comp
                        .compile_text_grammar_uncached(
                            TopLevelGrammar::from_json_schema(s.clone()),
                            "strict tool JSON schema",
                        )
                        .unwrap();
                    std::hint::black_box(g);
                }
                let r = comp
                    .compile_uncached(TopLevelGrammar::from_json_schema(composite))
                    .unwrap();
                std::hint::black_box(r);
            }));
        }
        for h in hu {
            h.join().unwrap();
        }
        let cold_uncached_ms = t_cold_u.elapsed().as_secs_f64() * 1e3;

        let cold_bar_sf = Arc::new(std::sync::Barrier::new(burst_threads));
        let t_cold_sf = std::time::Instant::now();
        let mut hs = Vec::new();
        for _ in 0..burst_threads {
            let comp = Arc::clone(&compiler);
            let tools = tool_schemas.clone();
            let composite = composite_schema.clone();
            let bar = Arc::clone(&cold_bar_sf);
            hs.push(std::thread::spawn(move || {
                bar.wait();
                for s in &tools {
                    let g = comp.compile_json_schema_text(s).unwrap();
                    std::hint::black_box(g);
                }
                let r = comp.compile_json_schema(&composite).unwrap();
                std::hint::black_box(r);
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let cold_sf_ms = t_cold_sf.elapsed().as_secs_f64() * 1e3;
        let cold_stats = compiler.cache_stats();

        // Part B: 5-trial median warm steady-state admission (100 reqs/trial).
        let iters = 100usize;
        let trials = 5usize;
        let mut uncached_trials = Vec::with_capacity(trials);
        let mut cached_trials = Vec::with_capacity(trials);
        let mut req_uncached_trials = Vec::with_capacity(trials);
        let mut req_cached_trials = Vec::with_capacity(trials);

        for _ in 0..trials {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                for s in &tool_schemas {
                    let g = compiler
                        .compile_text_grammar_uncached(
                            TopLevelGrammar::from_json_schema(s.clone()),
                            "strict tool JSON schema",
                        )
                        .unwrap();
                    std::hint::black_box(g);
                }
                let r = compiler
                    .compile_uncached(TopLevelGrammar::from_json_schema(composite_schema.clone()))
                    .unwrap();
                std::hint::black_box(r);
            }
            uncached_trials.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                for s in &tool_schemas {
                    let g = compiler.compile_json_schema_text(s).unwrap();
                    std::hint::black_box(g);
                }
                let r = compiler.compile_json_schema(&composite_schema).unwrap();
                std::hint::black_box(r);
            }
            cached_trials.push(t1.elapsed().as_secs_f64() * 1e3);

            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                let r = compiler
                    .compile_uncached(TopLevelGrammar::from_json_schema(composite_schema.clone()))
                    .unwrap();
                std::hint::black_box(r);
            }
            req_uncached_trials.push(t2.elapsed().as_secs_f64() * 1e3);

            let t3 = std::time::Instant::now();
            for _ in 0..iters {
                let r = compiler.compile_json_schema(&composite_schema).unwrap();
                std::hint::black_box(r);
            }
            req_cached_trials.push(t3.elapsed().as_secs_f64() * 1e3);
        }
        let median = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let uncached_ms = median(uncached_trials);
        let cached_ms = median(cached_trials);
        let req_uncached_ms = median(req_uncached_trials);
        let req_cached_ms = median(req_cached_trials);
        let stats = compiler.cache_stats();

        eprintln!(
            "BENCH_129K_COLD_BURST_{burst_threads}T: uncached={cold_uncached_ms:.3}ms single_flight={cold_sf_ms:.3}ms speedup={:.2}x | cold_stats=(req: h={},m={},c={},e={},b={}; txt: h={},m={},c={},e={},b={})",
            cold_uncached_ms / cold_sf_ms.max(1e-6),
            cold_stats.request.hits,
            cold_stats.request.misses,
            cold_stats.request.coalesced,
            cold_stats.request.entries,
            cold_stats.request.resident_bytes,
            cold_stats.text.hits,
            cold_stats.text.misses,
            cold_stats.text.coalesced,
            cold_stats.text.entries,
            cold_stats.text.resident_bytes,
        );
        eprintln!(
            "BENCH_129K_11TOOL_MEDIAN({trials}x{iters}): uncached={uncached_ms:.3}ms ({:.3}ms/req) cached={cached_ms:.3}ms ({:.3}ms/req) speedup={:.2}x | req_only: uncached={req_uncached_ms:.3}ms ({:.3}ms/req) cached={req_cached_ms:.3}ms ({:.3}ms/req) speedup={:.2}x | stats=(req: h={},m={},c={},b={}; txt: h={},m={},c={},b={})",
            uncached_ms / iters as f64,
            cached_ms / iters as f64,
            uncached_ms / cached_ms.max(1e-6),
            req_uncached_ms / iters as f64,
            req_cached_ms / iters as f64,
            req_uncached_ms / req_cached_ms.max(1e-6),
            stats.request.hits,
            stats.request.misses,
            stats.request.coalesced,
            stats.request.resident_bytes,
            stats.text.hits,
            stats.text.misses,
            stats.text.coalesced,
            stats.text.resident_bytes,
        );
        assert_eq!(cold_stats.request.misses, 1);
        assert_eq!(cold_stats.text.misses, 11);
        assert!(cold_sf_ms < cold_uncached_ms);
        assert!(cached_ms < uncached_ms);
    }
    #[test]
    fn speculative_mask_cache_advance_matches_uncached_reference_across_waves_and_edge_cases() {
        let tokenizer = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 258, &[256, 257], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 64},
                "mode": {"enum": ["read", "edit", "search"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 999},
                "ok": {"type": "boolean"}
            },
            "required": ["path", "mode", "limit", "ok"],
            "additionalProperties": false
        });
        let payload = br#"{"path":"crates/helios/src/grammar.rs","mode":"edit","limit":420,"ok":true}"#;
        let tokens: Vec<u32> = payload.iter().map(|&b| u32::from(b)).collect();

        // Multi-wave differential test: vary accepted draft count (0..=5), include bonus
        // divergence, full-draft acceptance, EOS finish, and deep_clone mid-stream.
        let mut cached = compiler.compile_json_schema(&schema).unwrap();
        let mut reference = compiler.compile_json_schema(&schema).unwrap();
        let words = cached.mask().len();
        let width = 6usize;
        let mut out = vec![0i32; width * words];
        let mut pos = 0usize;
        let mut wave = 0usize;

        while pos < tokens.len() {
            let max_drafts = 5usize;
            let accept_count = match wave % 5 {
                0 => 4, // 4 accepted drafts + 1 divergent bonus
                1 => 5, // all 5 drafts accepted + 1 bonus
                2 => 0, // immediate divergence on draft 0
                3 => 2, // partial acceptance + wrong draft at slot 2
                _ => 3,
            }
            .min(tokens.len() - pos);

            let mut drafts = Vec::with_capacity(max_drafts);
            for j in 0..max_drafts {
                if j < accept_count {
                    drafts.push(tokens[pos + j] as i32);
                } else if j == accept_count && pos + j < tokens.len() {
                    // Offer a different token (possibly allowed or disallowed) to force bonus divergence.
                    let alt = if tokens[pos + j] == u32::from(b' ') {
                        u32::from(b'!')
                    } else {
                        u32::from(b' ')
                    };
                    drafts.push(alt as i32);
                } else {
                    drafts.push(256); // EOS tail
                }
            }
            out.fill(-1);
            let valid = cached
                .fill_packed_masks_active(&drafts, width, width, words, &mut out)
                .unwrap();
            assert!(valid >= 1);

            // Commit `accept_count` matched drafts + 1 bonus token (if remaining).
            let commit_len = (accept_count + 1).min(tokens.len() - pos);
            for k in 0..commit_len {
                let tok = tokens[pos + k];
                cached.advance(tok).unwrap();
                reference.advance(tok).unwrap();
                assert_eq!(
                    cached.mask(),
                    reference.mask(),
                    "mask diverged at wave={wave} pos={} k={k}",
                    pos + k
                );
                assert_eq!(
                    cached.is_accepting(),
                    reference.is_accepting(),
                    "accepting diverged at wave={wave} pos={} k={k}",
                    pos + k
                );
                assert_eq!(cached.is_stopped(), reference.is_stopped());
            }

            // Verify `deep_clone` stays uncoupled and bit-identical even if a cache is populated.
            if wave == 2 {
                let mut cloned = cached.deep_clone();
                assert_eq!(cloned.mask(), reference.mask());
                assert!(cloned.speculative_cache.is_none());
                assert_eq!(cloned.speculative_cache_hits, 0);
                if pos + commit_len < tokens.len() {
                    let next_tok = tokens[pos + commit_len];
                    let mut ref_clone = reference.deep_clone();
                    cloned.advance(next_tok).unwrap();
                    ref_clone.advance(next_tok).unwrap();
                    assert_eq!(cloned.mask(), ref_clone.mask());
                }
            }
            pos += commit_len;
            wave += 1;
        }
        assert!(
            cached.speculative_cache_hits >= 25,
            "expected speculative cache hits across accepted drafts, got {}",
            cached.speculative_cache_hits
        );
        assert!(cached.is_accepting());
        assert!(reference.is_accepting());
        cached.advance(256).unwrap();
        reference.advance(256).unwrap();
        assert!(cached.is_stopped());
        assert!(cached.speculative_cache.is_none());
        assert_eq!(cached.mask(), reference.mask());

        // Verify `try_advance_unmasked` + `sync_mask` invalidates any populated cache cleanly.
        let mut unmasked = compiler.compile_json_schema(&schema).unwrap();
        let mut unmasked_ref = compiler.compile_json_schema(&schema).unwrap();
        let drafts: Vec<i32> = tokens[..5].iter().map(|&t| t as i32).collect();
        let _ = unmasked
            .fill_packed_masks_active(&drafts, width, width, words, &mut out)
            .unwrap();
        assert!(unmasked.try_advance_unmasked(tokens[0]).unwrap());
        assert!(unmasked_ref.try_advance_unmasked(tokens[0]).unwrap());
        unmasked.sync_mask().unwrap();
        unmasked_ref.sync_mask().unwrap();
        assert_eq!(unmasked.mask(), unmasked_ref.mask());
        unmasked.advance(tokens[1]).unwrap();
        unmasked_ref.advance(tokens[1]).unwrap();
        assert_eq!(unmasked.mask(), unmasked_ref.mask());
        assert_eq!(unmasked.speculative_cache_hits, 0);

        // Verify forbidden token clears cache and enters identical error state.
        let mut bad = compiler.compile_json_schema(&schema).unwrap();
        let _ = bad
            .fill_packed_masks_active(&drafts, width, width, words, &mut out)
            .unwrap();
        assert!(bad.advance(u32::from(b'Z')).is_err());
        assert!(bad.speculative_cache.is_none());
    }

    #[test]
    fn canonical_schema_and_validate_schema_nodes_match_legacy_reference_and_errors() {
        // Legacy Vec<&str> CanonicalSchema serializer for exact byte-for-byte parity.
        struct LegacyCanonical<'a>(&'a Value, usize);
        impl serde::Serialize for LegacyCanonical<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                use serde::ser::{SerializeMap, SerializeSeq};
                struct LegacySeq<'a>(&'a [Value], usize);
                impl serde::Serialize for LegacySeq<'_> {
                    fn serialize<S: serde::Serializer>(
                        &self,
                        serializer: S,
                    ) -> std::result::Result<S::Ok, S::Error> {
                        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                        for item in self.0 {
                            seq.serialize_element(&LegacyCanonical(item, self.1))?;
                        }
                        seq.end()
                    }
                }
                struct LegacyMap<'a>(&'a serde_json::Map<String, Value>, usize);
                impl serde::Serialize for LegacyMap<'_> {
                    fn serialize<S: serde::Serializer>(
                        &self,
                        serializer: S,
                    ) -> std::result::Result<S::Ok, S::Error> {
                        let mut map = serializer.serialize_map(Some(self.0.len()))?;
                        for (k, v) in self.0 {
                            map.serialize_entry(k, &LegacyCanonical(v, self.1))?;
                        }
                        map.end()
                    }
                }
                if self.1 > MAX_SCHEMA_DEPTH * 2 {
                    return self.0.serialize(serializer);
                }
                let Value::Object(obj) = self.0 else {
                    return self.0.serialize(serializer);
                };
                let has_applicator = ORDER_SENSITIVE_SCHEMA_APPLICATORS
                    .iter()
                    .any(|k| obj.contains_key(*k));
                let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
                if !has_applicator {
                    keys.sort_unstable();
                }
                let mut map = serializer.serialize_map(Some(obj.len()))?;
                for key in keys {
                    let val = &obj[key];
                    match key {
                        "additionalProperties"
                        | "additionalItems"
                        | "contains"
                        | "propertyNames"
                        | "not"
                        | "if"
                        | "then"
                        | "else"
                        | "unevaluatedProperties"
                        | "unevaluatedItems"
                        | "contentSchema" => {
                            map.serialize_entry(key, &LegacyCanonical(val, self.1 + 1))?;
                        }
                        "items" => match val {
                            Value::Object(_) => {
                                map.serialize_entry(key, &LegacyCanonical(val, self.1 + 1))?;
                            }
                            Value::Array(arr) => {
                                map.serialize_entry(key, &LegacySeq(arr, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        "prefixItems" | "allOf" | "anyOf" | "oneOf" => match val {
                            Value::Array(arr) => {
                                map.serialize_entry(key, &LegacySeq(arr, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        "properties"
                        | "patternProperties"
                        | "dependentSchemas"
                        | "$defs"
                        | "definitions" => match val {
                            Value::Object(child_map) => {
                                map.serialize_entry(key, &LegacyMap(child_map, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        _ => map.serialize_entry(key, val)?,
                    }
                }
                map.end()
            }
        }

        // Build >16-key object to cover the heap-spill branch in `CanonicalSchema::serialize`
        // alongside empty, single-key, <=16-key, and applicator-bearing objects.
        let mut wide_obj = serde_json::Map::new();
        for i in (0..20).rev() {
            wide_obj.insert(format!("k{i:02}"), json!(i));
        }
        let schemas = [
            json!({}),
            json!({"type": "string"}),
            json!({
                "required": ["a", "b"],
                "type": "object",
                "additionalProperties": {"minimum": 1, "type": "integer"},
                "properties": {
                    "b": {"maxLength": 8, "type": "string", "minLength": 1},
                    "a": {"items": [{"type": "boolean"}, {"maximum": 5, "type": "integer"}], "type": "array"}
                }
            }),
            json!({
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "title": "Nullable",
                "description": "order preserved because anyOf is present"
            }),
            Value::Object(wide_obj),
        ];
        for schema in &schemas {
            let new_bytes =
                serde_json::to_vec(&CanonicalSchema { value: schema, depth: 0 }).unwrap();
            let old_bytes = serde_json::to_vec(&LegacyCanonical(schema, 0)).unwrap();
            assert_eq!(new_bytes, old_bytes, "canonical mismatch for {schema}");
        }

        // Exact error message parity for `validate_schema_nodes` with reusable path buffer.
        let err_cases = [
            (json!(42), "schema $ must be an object or boolean"),
            (
                json!({"properties": {"x": {"$ref": "https://example.com/a"}}}),
                "schema $/properties/x/$ref must reference the same document",
            ),
            (
                json!({"properties": 123}),
                "schema $/properties must be an object",
            ),
            (
                json!({"anyOf": "bad"}),
                "schema $/anyOf must be an array",
            ),
            (
                json!({"anyOf": [{"type": "string"}, {"type": "object", "bogus": 1}]}),
                "unsupported JSON-schema keyword $/anyOf/1/bogus",
            ),
            (
                json!({"items": [{"type": "string"}, 99]}),
                "schema $/items/1 must be an object or boolean",
            ),
            (
                json!({"additionalProperties": {"unknown_kw": true}}),
                "unsupported JSON-schema keyword $/additionalProperties/unknown_kw",
            ),
        ];
        for (schema, expected_msg) in err_cases {
            let mut nodes = 0usize;
            let err = validate_schema_nodes(&schema, "$", 0, &mut nodes).unwrap_err();
            assert_eq!(err.to_string(), expected_msg, "error path mismatch for {schema}");
        }
    }

    #[test]
    #[ignore = "CPU release measurement of 256 distinct request schemas on 129,280-vocab tokenizer (32 MiB vs 48 MiB)"]
    fn bench_grammar_request_cache_256_distinct_schemas_129k_vocab() {
        let tokenizer = synthetic_129k_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 129_280, &[129_278, 129_279], &[]).unwrap();

        let mut old_budget_lru =
            BoundedGrammarLru::<usize>::new(REQUEST_GRAMMAR_CACHE_CAP, 32 * 1024 * 1024);
        let mut old_budget_evictions = 0u64;
        let mut prev_resident_bytes = 0usize;
        for i in 0..REQUEST_GRAMMAR_CACHE_CAP {
            let schema = json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 256},
                    "mode": {"enum": ["read", "edit", "search", "exec"]},
                    "start_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                    "end_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                    "request_slot": {"const": i}
                },
                "required": ["path", "mode", "request_slot"],
                "additionalProperties": false
            });
            let _ = compiler.compile_json_schema(&schema).unwrap();
            let key = GrammarCacheKey::from_json_schema(&schema).unwrap();
            let stats_now = compiler.cache_stats().request;
            let entry_bytes = stats_now.resident_bytes.saturating_sub(prev_resident_bytes);
            prev_resident_bytes = stats_now.resident_bytes;
            let value_bytes = entry_bytes.saturating_sub(key.bytes.len());
            if let InsertOutcome::Inserted { evicted } = old_budget_lru.insert(key, i, value_bytes)
            {
                old_budget_evictions += evicted;
            }
        }
        let stats = compiler.cache_stats().request;
        eprintln!(
            "BENCH_129K_256_REQUEST_SCHEMAS: entries={}/{} resident_bytes={} ({:.2} MiB, {:.1} KiB/entry) evictions={} skipped_key={} skipped_val={} | old_32MiB_entries={} old_32MiB_evictions={}",
            stats.entries,
            REQUEST_GRAMMAR_CACHE_CAP,
            stats.resident_bytes,
            stats.resident_bytes as f64 / (1024.0 * 1024.0),
            stats.resident_bytes as f64 / (stats.entries.max(1) as f64 * 1024.0),
            stats.evictions,
            stats.skipped_oversize_key,
            stats.skipped_oversize_value,
            old_budget_lru.len(),
            old_budget_evictions,
        );
        assert!(
            old_budget_evictions > 0,
            "32 MiB budget must bind prematurely below 256 distinct request schemas on 129k vocab"
        );
        assert_eq!(
            stats.entries, REQUEST_GRAMMAR_CACHE_CAP,
            "48 MiB MAX_REQUEST_CACHE_BYTES must hold all 256 distinct request schemas without byte-budget eviction"
        );
        assert_eq!(stats.evictions, 0);
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: SpeculativeMaskCache commit reuse vs uncached advance on 129k vocab"]
    fn bench_speculative_mask_cache_commit_ab_129k_vocab() {
        let tokenizer = synthetic_129k_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 129_280, &[129_278, 129_279], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 128},
                "mode": {"enum": ["read", "edit", "search", "exec"]},
                "start_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                "end_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                "summary": {"type": "string", "maxLength": 256},
                "ok": {"type": "boolean"}
            },
            "required": ["path", "mode", "start_line", "end_line", "summary", "ok"],
            "additionalProperties": false
        });
        let payload = br#"{"path":"helios/src/server/runtime/dp_ep_runtime.rs","mode":"edit","start_line":120,"end_line":185,"summary":"reuse precomputed speculative grammar masks across committed draft tokens","ok":true}"#;
        let tokens: Vec<u32> = payload.iter().map(|&b| u32::from(b)).collect();
        let template = compiler.compile_json_schema(&schema).unwrap();
        let words = template.mask().len();
        let width = 6usize; // D=5 drafts + 1 base position (Export 2 geometry)
        let mut out = vec![0i32; width * words];

        // Simulate realistic Export 2 D=5 speculative waves with `accept = 3` matched drafts
        // + 1 divergent bonus token = 4 committed tokens per wave (typical ~2.5-3.5 acc/rd).
        let run_arm = |use_cache: bool, out: &mut [i32]| -> (std::time::Duration, std::time::Duration, usize, usize) {
            let mut commit_elapsed = std::time::Duration::ZERO;
            let mut total_elapsed = std::time::Duration::ZERO;
            let mut total_hits = 0usize;
            let mut total_waves = 0usize;
            for _rep in 0..8 {
                let mut g = template.deep_clone();
                let mut pos = 0usize;
                while pos < tokens.len() {
                    let accept = 3usize.min(tokens.len() - pos);
                    let mut drafts = [129_278i32; 5];
                    for j in 0..5 {
                        if j < accept {
                            drafts[j] = tokens[pos + j] as i32;
                        } else if pos + j < tokens.len() {
                            drafts[j] = if tokens[pos + j] == u32::from(b' ') {
                                u32::from(b'!') as i32
                            } else {
                                u32::from(b' ') as i32
                            };
                        }
                    }
                    let t_wave = std::time::Instant::now();
                    let _ = g
                        .fill_packed_masks_active(&drafts, width, width, words, out)
                        .unwrap();
                    if !use_cache {
                        // Disable speculative mask reuse to measure exact pre-change commit cost.
                        g.clear_speculative_cache();
                    }
                    let commit_len = (accept + 1).min(tokens.len() - pos);
                    let t0 = std::time::Instant::now();
                    for k in 0..commit_len {
                        g.advance(tokens[pos + k]).unwrap();
                    }
                    commit_elapsed += t0.elapsed();
                    total_elapsed += t_wave.elapsed();
                    pos += commit_len;
                    total_waves += 1;
                }
                total_hits += g.speculative_cache_hits;
            }
            (commit_elapsed, total_elapsed, total_waves, total_hits)
        };

        // Warm up once before interleaved A/B/B/A measurement.
        let _ = run_arm(false, &mut out);
        let _ = run_arm(true, &mut out);
        let mut base_commit_us = Vec::new();
        let mut opt_commit_us = Vec::new();
        let mut base_total_us = Vec::new();
        let mut opt_total_us = Vec::new();
        let mut last_hits = 0usize;
        let mut last_waves = 0usize;
        for round in 0..3 {
            let (b, o) = if round % 2 == 0 {
                (run_arm(false, &mut out), run_arm(true, &mut out))
            } else {
                let o = run_arm(true, &mut out);
                let b = run_arm(false, &mut out);
                (b, o)
            };
            base_commit_us.push(b.0.as_secs_f64() * 1e6 / b.2 as f64);
            base_total_us.push(b.1.as_secs_f64() * 1e6 / b.2 as f64);
            opt_commit_us.push(o.0.as_secs_f64() * 1e6 / o.2 as f64);
            opt_total_us.push(o.1.as_secs_f64() * 1e6 / o.2 as f64);
            last_waves = o.2;
            last_hits = o.3;
        }
        base_commit_us.sort_by(|a, b| a.total_cmp(b));
        opt_commit_us.sort_by(|a, b| a.total_cmp(b));
        base_total_us.sort_by(|a, b| a.total_cmp(b));
        opt_total_us.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH_SPEC_MASK_CACHE_129K(D=5,acc=3,waves={last_waves},hits={last_hits}): commit uncached={:.2}us/wv cached={:.2}us/wv ({:.2}x) runs=({:.2?} vs {:.2?}) | total(fill+commit) uncached={:.2}us/wv cached={:.2}us/wv ({:.2}x) runs=({:.2?} vs {:.2?})",
            base_commit_us[1],
            opt_commit_us[1],
            base_commit_us[1] / opt_commit_us[1],
            base_commit_us,
            opt_commit_us,
            base_total_us[1],
            opt_total_us[1],
            base_total_us[1] / opt_total_us[1],
            base_total_us,
            opt_total_us,
        );
        assert!(last_hits > 0);
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: zero-alloc validate_schema_nodes + stack-sorted CanonicalSchema"]
    fn bench_canonical_schema_and_validate_ab() {
        // Legacy format!-allocating validate_schema_nodes for apples-to-apples comparison.
        fn legacy_validate(
            schema: &Value,
            path: &str,
            depth: usize,
            nodes: &mut usize,
        ) -> Result<()> {
            *nodes += 1;
            if depth > MAX_SCHEMA_DEPTH || *nodes > MAX_SCHEMA_NODES {
                return Err(Error::admission(
                    AdmissionError::Grammar,
                    "JSON schema exceeds the depth or node limit",
                ));
            }
            if schema.is_boolean() {
                return Ok(());
            }
            let object = schema.as_object().ok_or_else(|| {
                Error::admission(
                    AdmissionError::Grammar,
                    format!("schema {path} must be an object or boolean"),
                )
            })?;
            for (key, value) in object {
                let child = format!("{path}/{key}");
                match key.as_str() {
                    "$ref" => {
                        if !value.as_str().is_some_and(|r| r.starts_with('#')) {
                            return Err(Error::admission(
                                AdmissionError::Grammar,
                                format!("schema {child} must reference the same document"),
                            ));
                        }
                    }
                    "$defs" | "definitions" | "properties" | "patternProperties" => {
                        let entries = value.as_object().ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Grammar,
                                format!("schema {child} must be an object"),
                            )
                        })?;
                        for (name, nested) in entries {
                            legacy_validate(nested, &format!("{child}/{name}"), depth + 1, nodes)?;
                        }
                    }
                    "anyOf" | "oneOf" | "allOf" | "prefixItems" => {
                        let entries = value.as_array().ok_or_else(|| {
                            Error::admission(
                                AdmissionError::Grammar,
                                format!("schema {child} must be an array"),
                            )
                        })?;
                        for (index, nested) in entries.iter().enumerate() {
                            legacy_validate(nested, &format!("{child}/{index}"), depth + 1, nodes)?;
                        }
                    }
                    "items" if value.is_array() => {
                        for (index, nested) in value.as_array().unwrap().iter().enumerate() {
                            legacy_validate(nested, &format!("{child}/{index}"), depth + 1, nodes)?;
                        }
                    }
                    "items" | "additionalItems" | "additionalProperties" => {
                        legacy_validate(value, &child, depth + 1, nodes)?;
                    }
                    "$anchor" | "$schema" | "$id" | "id" | "$comment" | "title" | "description"
                    | "default" | "readOnly" | "writeOnly" | "examples" | "contentMediaType"
                    | "contentEncoding" | "const" | "enum" | "type" | "minItems" | "maxItems"
                    | "required" | "minProperties" | "maxProperties" | "minLength"
                    | "maxLength" | "pattern" | "format" | "minimum" | "maximum"
                    | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {}
                    _ => {
                        return Err(Error::admission(
                            AdmissionError::Grammar,
                            format!("unsupported JSON-schema keyword {child}"),
                        ));
                    }
                }
            }
            Ok(())
        }

        let schema = json!({
            "type": "object",
            "title": "CodingAgentToolCall",
            "description": "Structured tool arguments with nested constraints",
            "additionalProperties": false,
            "required": ["path", "edits", "options", "mode"],
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 256, "pattern": "^[a-zA-Z0-9_./-]+$"},
                "mode": {"type": "string", "enum": ["read", "edit", "search", "exec"]},
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 32,
                    "items": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["start_line", "end_line", "replacement"],
                        "properties": {
                            "start_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                            "end_line": {"type": "integer", "minimum": 1, "maximum": 100000},
                            "replacement": {"type": "string", "maxLength": 16384},
                            "comment": {"type": "string", "maxLength": 256}
                        }
                    }
                },
                "options": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "dry_run": {"type": "boolean"},
                        "context_lines": {"type": "integer", "minimum": 0, "maximum": 20},
                        "encoding": {"type": "string", "enum": ["utf-8", "ascii"]},
                        "tags": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 32}}
                    }
                }
            }
        });

        const ITERS: usize = 5_000;
        let mut base_val = Vec::new();
        let mut opt_val = Vec::new();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            let mut sum = 0usize;
            for _ in 0..ITERS {
                let mut n = 0;
                legacy_validate(&schema, "$", 0, &mut n).unwrap();
                sum += n;
            }
            std::hint::black_box(sum);
            base_val.push(t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64);

            let t1 = std::time::Instant::now();
            let mut sum = 0usize;
            for _ in 0..ITERS {
                let mut n = 0;
                validate_schema_nodes(&schema, "$", 0, &mut n).unwrap();
                sum += n;
            }
            std::hint::black_box(sum);
            opt_val.push(t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64);
        }
        base_val.sort_by(|a, b| a.total_cmp(b));
        opt_val.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH_VALIDATE_SCHEMA_NODES(iters={ITERS}): legacy={:.2}us opt={:.2}us speedup={:.2}x | runs base={:.2?} opt={:.2?}",
            base_val[1],
            opt_val[1],
            base_val[1] / opt_val[1],
            base_val,
            opt_val,
        );

        struct LegacyCanonicalBench<'a>(&'a Value, usize);
        impl serde::Serialize for LegacyCanonicalBench<'_> {
            fn serialize<S: serde::Serializer>(
                &self,
                serializer: S,
            ) -> std::result::Result<S::Ok, S::Error> {
                use serde::ser::{SerializeMap, SerializeSeq};
                struct LegacySeq<'a>(&'a [Value], usize);
                impl serde::Serialize for LegacySeq<'_> {
                    fn serialize<S: serde::Serializer>(
                        &self,
                        serializer: S,
                    ) -> std::result::Result<S::Ok, S::Error> {
                        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
                        for item in self.0 {
                            seq.serialize_element(&LegacyCanonicalBench(item, self.1))?;
                        }
                        seq.end()
                    }
                }
                struct LegacyMap<'a>(&'a serde_json::Map<String, Value>, usize);
                impl serde::Serialize for LegacyMap<'_> {
                    fn serialize<S: serde::Serializer>(
                        &self,
                        serializer: S,
                    ) -> std::result::Result<S::Ok, S::Error> {
                        let mut map = serializer.serialize_map(Some(self.0.len()))?;
                        for (k, v) in self.0 {
                            map.serialize_entry(k, &LegacyCanonicalBench(v, self.1))?;
                        }
                        map.end()
                    }
                }
                if self.1 > MAX_SCHEMA_DEPTH * 2 {
                    return self.0.serialize(serializer);
                }
                let Value::Object(obj) = self.0 else {
                    return self.0.serialize(serializer);
                };
                let has_applicator = ORDER_SENSITIVE_SCHEMA_APPLICATORS
                    .iter()
                    .any(|k| obj.contains_key(*k));
                let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
                if !has_applicator {
                    keys.sort_unstable();
                }
                let mut map = serializer.serialize_map(Some(obj.len()))?;
                for key in keys {
                    let val = &obj[key];
                    match key {
                        "additionalProperties"
                        | "additionalItems"
                        | "contains"
                        | "propertyNames"
                        | "not"
                        | "if"
                        | "then"
                        | "else"
                        | "unevaluatedProperties"
                        | "unevaluatedItems"
                        | "contentSchema" => {
                            map.serialize_entry(key, &LegacyCanonicalBench(val, self.1 + 1))?;
                        }
                        "items" => match val {
                            Value::Object(_) => {
                                map.serialize_entry(key, &LegacyCanonicalBench(val, self.1 + 1))?;
                            }
                            Value::Array(arr) => {
                                map.serialize_entry(key, &LegacySeq(arr, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        "prefixItems" | "allOf" | "anyOf" | "oneOf" => match val {
                            Value::Array(arr) => {
                                map.serialize_entry(key, &LegacySeq(arr, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        "properties"
                        | "patternProperties"
                        | "dependentSchemas"
                        | "$defs"
                        | "definitions" => match val {
                            Value::Object(child_map) => {
                                map.serialize_entry(key, &LegacyMap(child_map, self.1 + 1))?;
                            }
                            _ => map.serialize_entry(key, val)?,
                        },
                        _ => map.serialize_entry(key, val)?,
                    }
                }
                map.end()
            }
        }

        let mut base_canon = Vec::new();
        let mut opt_canon = Vec::new();
        for round in 0..3 {
            let run_base = || {
                let t0 = std::time::Instant::now();
                let mut acc = 0u64;
                for _ in 0..ITERS {
                    let bytes = serde_json::to_vec(&LegacyCanonicalBench(&schema, 0)).unwrap();
                    let k = GrammarCacheKey::from_bytes(bytes).unwrap();
                    acc ^= k.hash;
                }
                std::hint::black_box(acc);
                t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64
            };
            let run_opt = || {
                let t0 = std::time::Instant::now();
                let mut acc = 0u64;
                for _ in 0..ITERS {
                    let mut bytes = Vec::with_capacity(512);
                    serde_json::to_writer(&mut bytes, &CanonicalSchema { value: &schema, depth: 0 })
                        .unwrap();
                    let k = GrammarCacheKey::from_bytes(bytes).unwrap();
                    acc ^= k.hash;
                }
                std::hint::black_box(acc);
                t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64
            };
            if round % 2 == 0 {
                base_canon.push(run_base());
                opt_canon.push(run_opt());
            } else {
                opt_canon.push(run_opt());
                base_canon.push(run_base());
            }
        }
        base_canon.sort_by(|a, b| a.total_cmp(b));
        opt_canon.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH_CANONICAL_SCHEMA_KEY(iters={ITERS}): legacy={:.2}us opt={:.2}us speedup={:.2}x | runs base={:.2?} opt={:.2?}",
            base_canon[1],
            opt_canon[1],
            base_canon[1] / opt_canon[1],
            base_canon,
            opt_canon
        );
    }

    #[test]
    fn o1_lru_differential_parity_matches_legacy_clock_scan() {
        struct LegacyEntry<V> {
            value: V,
            resident_bytes: usize,
            last_used: u64,
        }
        struct LegacyLru<V> {
            cap: usize,
            max_bytes: usize,
            resident_bytes: usize,
            clock: u64,
            entries: HashMap<GrammarCacheKey, LegacyEntry<V>>,
        }
        impl<V: Clone> LegacyLru<V> {
            fn new(cap: usize, max_bytes: usize) -> Self {
                Self {
                    cap: cap.max(1),
                    max_bytes,
                    resident_bytes: 0,
                    clock: 0,
                    entries: HashMap::new(),
                }
            }
            fn tick(&mut self) -> u64 {
                self.clock = self.clock.wrapping_add(1);
                self.clock
            }
            fn get(&mut self, key: &GrammarCacheKey) -> Option<V> {
                let now = self.tick();
                let entry = self.entries.get_mut(key)?;
                entry.last_used = now;
                Some(entry.value.clone())
            }
            fn insert(&mut self, key: GrammarCacheKey, value: V, value_bytes: usize) -> InsertOutcome {
                let entry_bytes = key.bytes.len().saturating_add(value_bytes);
                if entry_bytes > self.max_bytes {
                    return InsertOutcome::SkippedOversize;
                }
                let now = self.tick();
                if let Some(existing) = self.entries.get_mut(&key) {
                    existing.last_used = now;
                    return InsertOutcome::Updated;
                }
                let mut evicted = 0u64;
                while !self.entries.is_empty()
                    && (self.entries.len() >= self.cap
                        || self.resident_bytes.saturating_add(entry_bytes) > self.max_bytes)
                {
                    let Some(victim) = self
                        .entries
                        .iter()
                        .min_by_key(|(_, entry)| entry.last_used)
                        .map(|(k, _)| k.clone())
                    else {
                        break;
                    };
                    if let Some(removed) = self.entries.remove(&victim) {
                        self.resident_bytes =
                            self.resident_bytes.saturating_sub(removed.resident_bytes);
                        evicted += 1;
                    }
                }
                self.resident_bytes = self.resident_bytes.saturating_add(entry_bytes);
                self.entries.insert(
                    key,
                    LegacyEntry {
                        value,
                        resident_bytes: entry_bytes,
                        last_used: now,
                    },
                );
                InsertOutcome::Inserted { evicted }
            }
        }

        let keys: Vec<GrammarCacheKey> = (0..48usize)
            .map(|i| {
                let payload = format!("key_{i:02}_{}", "x".repeat(i % 17));
                GrammarCacheKey::from_bytes(payload.into_bytes()).unwrap()
            })
            .collect();

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for (cap, max_bytes) in [(1usize, 128usize), (4, 256), (12, 600), (24, 1200)] {
            let mut opt = BoundedGrammarLru::<u32>::new(cap, max_bytes);
            let mut legacy = LegacyLru::<u32>::new(cap, max_bytes);
            for step in 0..1_500u32 {
                let idx = (next_u64() as usize) % keys.len();
                let key = &keys[idx];
                if next_u64() % 3 == 0 {
                    // Alternate between owned `get` and borrowed `get_borrowed`.
                    let got_opt = if step % 2 == 0 {
                        opt.get(key)
                    } else {
                        let borrowed = key.as_borrowed();
                        opt.get_borrowed(&borrowed)
                    };
                    let got_leg = legacy.get(key);
                    assert_eq!(got_opt, got_leg, "get mismatch cap={cap} step={step}");
                } else {
                    let vbytes = match next_u64() % 11 {
                        0 => max_bytes + 1, // oversize
                        _ => ((next_u64() as usize) % (max_bytes / 2 + 1)).max(1),
                    };
                    let out_opt = opt.insert(key.clone(), step, vbytes);
                    let out_leg = legacy.insert(key.clone(), step, vbytes);
                    assert_eq!(out_opt, out_leg, "insert mismatch cap={cap} step={step}");
                }
                assert_eq!(opt.len(), legacy.entries.len());
                assert_eq!(opt.resident_bytes, legacy.resident_bytes);
                // Verify intrusive linked-list structural invariants.
                let mut count = 0usize;
                let mut cur = opt.head;
                let mut prev = LRU_NONE;
                while cur != LRU_NONE {
                    let slot = opt.slots[cur as usize].as_ref().expect("live linked slot");
                    assert_eq!(slot.prev, prev);
                    assert_eq!(opt.entries.get(&slot.key), Some(&cur));
                    prev = cur;
                    cur = slot.next;
                    count += 1;
                    assert!(count <= opt.len());
                }
                assert_eq!(prev, opt.tail);
                assert_eq!(count, opt.len());
            }
            // Final membership parity check across all keys.
            for key in &keys {
                assert_eq!(opt.entries.contains_key(key), legacy.entries.contains_key(key));
            }
        }
    }

    #[test]
    fn json_value_byte_len_and_canonical_single_lark_match_serde_json_exactly() {
        // Exhaustive byte-level SWAR check across all 256 byte values and alignments.
        for len in 0..=18 {
            let mut buf = vec![b'a'; len];
            for pos in 0..len {
                for byte in 0u8..=255 {
                    buf[pos] = byte;
                    let expected = buf
                        .iter()
                        .position(|&b| b < 0x20 || b == b'"' || b == b'\\');
                    assert_eq!(
                        first_json_escape_byte(&buf),
                        expected,
                        "len={len} pos={pos} byte=0x{byte:02x}"
                    );
                }
                buf[pos] = b'a';
            }
        }

        // Exact length parity with `serde_json::to_vec` across escapes, UTF-8, ints, floats.
        let all_ctrl: String = (0u8..=0x25).map(char::from).collect();
        let sample = json!({
            "null": null,
            "t": true,
            "f": false,
            "ints": [0, 1, 9, 10, 99, 100, -1, -9, -10, -99, i64::MIN, i64::MAX, u64::MAX],
            "floats": [0.0, -0.5, 3.141592653589793, 1e25],
            "plain": "0123456789abcdefghijklmnopqrstuvwxyz",
            "escaped": format!("q\"s\\c{all_ctrl}日本語🚀"),
            "empty_obj": {},
            "empty_arr": [],
            "nested": [{"k\"1": "\n\t\r\u{0008}\u{000c}\u{0000}\u{001f}"}]
        });
        let expected_len = serde_json::to_vec(&sample).unwrap().len();
        assert_eq!(json_value_byte_len(&sample).unwrap(), expected_len);

        // `CanonicalSingleLark` must match `CanonicalTopLevelGrammar(&TopLevelGrammar::from_lark(...))` byte-for-byte.
        for lark in [
            "start: /[a-z]+/\n",
            "start: \"hello \\\"world\\\"\" /[0-9]{1,4}/\n",
            "start: \"日本語\" | /[a-z0-9_]+/\n",
        ] {
            let expected = serde_json::to_vec(&CanonicalTopLevelGrammar(
                &TopLevelGrammar::from_lark(lark.to_owned()),
            ))
            .unwrap();
            let got = serde_json::to_vec(&CanonicalSingleLark(lark)).unwrap();
            assert_eq!(got, expected, "CanonicalSingleLark mismatch for {lark:?}");
        }

        // Verify `with_serialized_key` resets TLS buffer capacity after an oversized serialization.
        let big = Value::String("a".repeat(TLS_KEY_BUF_CAP_LIMIT + 1024));
        with_serialized_key(&CanonicalSingleJsonSchema(&big), |key| {
            assert!(key.is_some());
        });
        GRAMMAR_KEY_BUF.with(|cell| {
            let buf = cell.borrow();
            assert!(buf.is_empty());
            assert!(buf.capacity() <= TLS_KEY_BUF_CAP_LIMIT);
        });
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: O(1) LRU, zero-alloc keys, SWAR size check, stack-linked schema validation"]
    fn bench_grammar_cache_and_schema_hot_paths_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        fn build_tool_schema(idx: usize) -> Value {
            json!({
                "type": "object",
                "title": format!("tool_{idx:02}_args"),
                "description": format!("Structured payload for tool_{idx:02}"),
                "properties": {
                    "query": {"type": "string", "description": "Query string to execute"},
                    "namespace": {"type": "string", "enum": ["default", "prod", "staging", "canary"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                    "filters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "op": {"type": "string", "enum": ["eq", "ne", "gt", "lt"]},
                                "value": {"type": ["string", "integer", "boolean"]}
                            },
                            "required": ["field", "op", "value"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["query", "namespace"],
                "additionalProperties": false
            })
        }

        let schema_16 = json!({
            "type": "object",
            "properties": {
                "calls": {
                    "type": "array",
                    "items": {
                        "anyOf": (0..16).map(build_tool_schema).collect::<Vec<_>>()
                    }
                }
            },
            "required": ["calls"],
            "additionalProperties": false
        });
        let schema_small = json!({
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "score": {"type": "integer", "minimum": 0, "maximum": 100}
            },
            "required": ["answer", "score"],
            "additionalProperties": false
        });
        let lark_src = "start: /[a-z_]{1,16}/ \"=\" /[0-9]{1,8}/";

        let tokenizer = byte_tokenizer();
        let compiler = GrammarCompiler::new(&tokenizer, 258, &[256], &[]).unwrap();
        // Warm caches.
        let _ = compiler.compile_json_schema(&schema_16).unwrap();
        let _ = compiler.compile_json_schema(&schema_small).unwrap();
        let _ = compiler.compile_json_schema_text(&schema_16).unwrap();
        let _ = compiler.compile_text("lark", lark_src).unwrap();
        #[cfg(feature = "server")]
        let regexes: Vec<String> = (0..64)
            .map(|i| format!("^[a-z]{{1,8}}_{i:02}_[0-9]{{2,6}}$"))
            .collect();
        #[cfg(feature = "server")]
        for rx in &regexes {
            compiler.validate_regex_pattern(rx).unwrap();
        }

        // Prebuild 1024 keys for cap=512 eviction churn benchmark.
        let lru_keys: Vec<GrammarCacheKey> = (0..1024usize)
            .map(|i| {
                GrammarCacheKey::from_bytes(format!("schema_cache_entry_{i:04}").into_bytes())
                    .unwrap()
            })
            .collect();
        let mut lru = BoundedGrammarLru::<u32>::new(512, 64 * 1024 * 1024);
        for (i, k) in lru_keys.iter().take(512).enumerate() {
            lru.insert(k.clone(), i as u32, 1024);
        }

        let mut checksum = 0u64;
        let mut run = |name: &str, iters: usize, f: &mut dyn FnMut() -> u64| {
            for _ in 0..32 {
                checksum ^= black_box(f());
            }
            let start = Instant::now();
            for _ in 0..iters {
                checksum = checksum.wrapping_add(black_box(f()));
            }
            let elapsed_ns = start.elapsed().as_nanos() as f64;
            println!(
                "BENCH {name}: {:.1} ns/op ({iters} iters, {:.2} ms)",
                elapsed_ns / iters as f64,
                elapsed_ns / 1e6
            );
        };

        let mut lru_cursor = 512usize;
        run("lru_eviction_churn_cap512", 20_000, &mut || {
            let k = &lru_keys[lru_cursor & 1023];
            lru_cursor = lru_cursor.wrapping_add(1);
            match lru.insert(k.clone(), lru_cursor as u32, 1024) {
                InsertOutcome::Inserted { evicted } => evicted + 1,
                InsertOutcome::Updated => 2,
                InsertOutcome::SkippedOversize => 0,
            }
        });
        run("validate_schema_nodes_16tools", 20_000, &mut || {
            let mut nodes = 0usize;
            validate_schema_nodes(black_box(&schema_16), "$", 0, &mut nodes).unwrap();
            nodes as u64
        });
        #[cfg(feature = "server")]
        {
            let mut rx_idx = 0usize;
            run("validate_regex_pattern_hit", 50_000, &mut || {
                let rx = &regexes[rx_idx & 63];
                rx_idx = rx_idx.wrapping_add(1);
                compiler.validate_regex_pattern(black_box(rx)).is_ok() as u64
            });
        }
        run("compile_json_schema_hit_small", 2_000, &mut || {
            let g = compiler.compile_json_schema(black_box(&schema_small)).unwrap();
            g.mask().len() as u64
        });
        run("compile_json_schema_hit_16tools", 1_000, &mut || {
            let g = compiler.compile_json_schema(black_box(&schema_16)).unwrap();
            g.mask().len() as u64
        });
        run("compile_text_lark_hit", 2_000, &mut || {
            let g = compiler.compile_text("lark", black_box(lark_src)).unwrap();
            g.description.len() as u64
        });
        println!("BENCH checksum={checksum}");
    }
}

#[cfg(all(test,feature="server"))]
mod recipient_tests {
    use super::*;
    use serde_json::json;
    use crate::output::tagged::OutputStart;

    #[test]
    #[ignore = "requires FLARE_MUSE_SPARK_SNAPSHOT checkpoint tokenizer"]
    fn recipient_headers_constrain_checkpoint_answers_and_tool_recipients() {
        let snapshot=std::path::PathBuf::from(std::env::var_os("FLARE_MUSE_SPARK_SNAPSHOT").unwrap());
        let tokenizer=Tokenizer::from_file(snapshot.join("tokenizer.json")).unwrap();
        let controls=["<|start|>","<|message|>","<|eom|>","<|eot|>"].map(|s|(tokenizer.token_to_id(s).unwrap(),s.to_owned()));
        let compiler=GrammarCompiler::new(&tokenizer,tokenizer.get_vocab_size(true),&[200001,200008],&controls).unwrap();
        let envelope=|start,tools:Vec<String>| OutputEnvelope {
            recipient:Some(RecipientEnvelope{syntax:crate::model::contract::ToolParserKind::Atem,start,tools}),reasoning_end:None,tool:None,function:None,
            tool_ends_reasoning:false,tool_body_start:false,response:None,message_close:None,
        };
        let answer=r#"{"ok":true}"#;
        let tool=" to=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">café</atem:parameter></atem:invoke></atem:function_calls>";
        let resume="<|eom|><|start|>assistant";
        let reasoning=format!(" to=self<|message|>Plan 世界{resume}");
        let commentary=format!(" to=commentary<|message|>Checking.{resume}");
        for (start,tools,text,valid) in [
            (OutputStart::RecipientHeader,vec![],format!(" to=user<|message|>{answer}"),true),
            (OutputStart::RecipientHeader,vec![],format!("{reasoning}{commentary} to=user<|message|>{answer}"),true),
            (OutputStart::RecipientHeader,vec![]," to=user<|message|>{\"ok\":false}".into(),false),
            (OutputStart::RecipientHeader,vec![],tool.into(),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.into(),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],format!("{reasoning}{tool}{resume}{commentary}{tool}"),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("to=lookup","to=other"),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("name=\"lookup\"", "name=\"other\""),false),
            (OutputStart::RecipientHeader,vec!["lookup".into(),"other".into()],tool.replace("name=\"lookup\"", "name=\"other\""),false),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("to=lookup", "to=tool"),true),
            (OutputStart::RecipientHeader,vec!["lookup".into()],tool.replace("</atem:function_calls>", "<atem:invoke name=\"lookup\"></atem:invoke></atem:function_calls>"),false),
            (OutputStart::Reasoning,vec![],format!("Plan{resume} to=user<|message|>{answer}"),true),
            (OutputStart::Content,vec![],answer.into(),true),
            (OutputStart::RecipientFrame,vec![],format!("<|start|>assistant{reasoning} to=user<|message|>{answer}"),true),
            (OutputStart::RecipientFrame,vec![],format!(" to=user<|message|>{answer}"),false),
        ] {
            let mut request=compiler.compile_json_schema_in(&json!({"const":{"ok":true}}),Some(&envelope(start,tools))).unwrap();
            let tokens=tokenizer.encode(text.clone(),false).unwrap().get_ids().to_vec();
            let accepted=tokens.into_iter().all(|id|request.advance(id).is_ok()) && request.advance(200008).is_ok();
            assert_eq!(accepted,valid,"{text}");
        }
    }

}
