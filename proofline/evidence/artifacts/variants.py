"""One cache walk's index of disjoint kernel compilations.

A directory and the complete kernel symbol narrow the candidates. Architecture,
compilation hashes and artifact stems then decide whether records may be joined.
"""

from __future__ import annotations

import re
from typing import Any, TypeAlias

from .triton_metadata import _format_variant_id
from .values import _norm_arch_exact

VariantKey: TypeAlias = tuple[str, str, str, int]
Variant: TypeAlias = dict[str, Any]
Scope: TypeAlias = dict[VariantKey, Variant]


class VariantIndex:
    def __init__(self, warnings: list[str]) -> None:
        self._scopes: dict[tuple[str, str], Scope] = {}
        self._warnings: list[str] = warnings
        self.ambiguous: bool = False

    def ordered(self) -> list[Variant]:
        # Keep the original stable (directory, architecture, name, sequence) order.
        keys: list[VariantKey] = sorted(key for scope in self._scopes.values() for key in scope)
        return [self._scopes[key[0], key[2]][key] for key in keys]

    def has_ast(self, directory: str, symbol: str) -> bool:
        scope: Scope = self._scopes.get((directory, symbol), {})
        return any(v["inductor_ast"] is not None for v in scope.values())

    def _new_variant(self, rdir: str, arch_tag: str, kname: str, seq_idx: int) -> dict[str, Any]:
        key = (rdir, arch_tag, kname, seq_idx)
        v = {
            "variant_id": _format_variant_id(rdir, arch_tag, kname, seq_idx),
            "cache_subdir": rdir,
            "arch": arch_tag or None,
            "kernel_name": kname,
            "duplicate_index": seq_idx,
            "compilation_hash": None,
            "source_stems": [],
            "compiled_stems": [],
            "artifact_stems": [],
            "artifact_paths": [],
            "attachment_ambiguous": False,
            "compiler_metadata_conflict": False,
            "pytorch_source_lines": [],
            "source_notes_truncated": False,
            "source_provenance_file": None,
            "source_provenance_scope": None,
            "inductor_ast": None,
            "triton_metadata": None,
            "ptx_audit": None,
            "sass_audit": None,
            "ptxas_entry": None,
            "compiled_regs": None,
            "compiled_shared_bytes": None,
            "triton_n_spills": None,
            "ptxas_spill_store_bytes": None,
            "ptxas_spill_load_bytes": None,
            "sass_local_mem_ops": None,
            "spill_evidence_status": None,
        }
        self._scopes[rdir, kname][key] = v
        return v

    @staticmethod
    def _record_artifact(
        v: dict[str, Any],
        path_str: str | None,
        stem: str | None,
        comp_hash: str | None,
        *,
        is_compiled: bool,
    ) -> None:
        if comp_hash and v.get("compilation_hash") is None:
            v["compilation_hash"] = comp_hash
        if stem:
            if stem not in v["artifact_stems"]:
                v["artifact_stems"].append(stem)
            target_stems = v["compiled_stems"] if is_compiled else v["source_stems"]
            if stem not in target_stems:
                target_stems.append(stem)
        if path_str and path_str not in v["artifact_paths"]:
            v["artifact_paths"].append(path_str)

    def _promote_stub(self, old_key: tuple[str, str, str, int], a_norm: str) -> dict[str, Any]:
        rdir, _, kname, old_seq = old_key
        variants: Scope = self._scopes[rdir, kname]
        v = variants.pop(old_key)
        new_seq = old_seq
        while (rdir, a_norm, kname, new_seq) in variants:
            new_seq += 1
        v["arch"] = a_norm
        v["duplicate_index"] = new_seq
        v["variant_id"] = _format_variant_id(rdir, a_norm, kname, new_seq)
        variants[(rdir, a_norm, kname, new_seq)] = v
        return v

    def claim(
        self,
        rdir: str,
        arch_tag: str | None,
        kname: str,
        field_to_set: str,
        *,
        comp_hash: str | None = None,
        artifact_stem: str | None = None,
        artifact_path: str | None = None,
        regs_hint: int | None = None,
        force_new: bool = False,
    ) -> dict[str, Any]:
        """Join artifacts ONLY via verified compilation hash, unique compiled stem, or unambiguous single variant."""
        variants: Scope = self._scopes.setdefault((rdir, kname), {})
        # Canonicalize `sm90` / `sm_90` consistently during cache variant construction
        if arch_tag and str(arch_tag).strip():
            _na = _norm_arch_exact(str(arch_tag))
            _m_sm = re.fullmatch(r"sm(\d+[a-z]?)", _na)
            a_norm = f"sm_{_m_sm.group(1)}" if _m_sm else _na
        else:
            a_norm = ""
        is_compiled_field = field_to_set in (
            "triton_metadata",
            "ptx_audit",
            "sass_audit",
            "ptxas_entry",
        )
        if force_new:
            seq_idx = 0
            while (rdir, a_norm, kname, seq_idx) in variants:
                seq_idx += 1
            v_new = self._new_variant(rdir, a_norm, kname, seq_idx)
            self._record_artifact(
                v_new, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field
            )
            return v_new

        # Collect existing variants for `(rdir, kname)` with compatible arch (exact arch or arch-less static-only stub)
        same_arch_all = sorted(k for k in variants if k[1] == a_norm)
        stub_keys = sorted(
            k
            for k in variants
            if a_norm
            and k[1] == ""
            and variants[k].get("triton_metadata") is None
            and variants[k].get("sass_audit") is None
            and variants[k].get("ptxas_entry") is None
        )
        same_scope_all = same_arch_all + stub_keys

        compat_keys: list[tuple[str, str, str, int]] = []
        for k in same_scope_all:
            v = variants[k]
            if v.get(field_to_set) is not None:
                continue
            if comp_hash and v.get("compilation_hash") and v["compilation_hash"] != comp_hash:
                continue
            compat_keys.append(k)

        chosen_key: tuple[str, str, str, int] | None = None
        matched_by_hash = False
        # Priority 1: exact compilation_hash match
        if comp_hash:
            hash_hits = [k for k in compat_keys if variants[k].get("compilation_hash") == comp_hash]
            if len(hash_hits) == 1:
                chosen_key = hash_hits[0]
                matched_by_hash = True
            elif len(hash_hits) > 1:
                self.ambiguous = True
                self._warnings.append(
                    f"Ambiguous duplicate hash {comp_hash!r} for {kname} in {rdir or '.'}; keeping unlinked variant."
                )
                chosen_key = None
            elif (
                len(same_scope_all) == 1
                and len(compat_keys) == 1
                and variants[compat_keys[0]].get("compilation_hash") is None
            ):
                # Single hash-less static stub in dir -> safe to bind (still subject to unified compiled-identity check below)
                chosen_key = compat_keys[0]
        _GENERIC_STEMS = frozenset({"output_code", "ptxas", "sass", "dump", "kernel", "triton"})
        # Priority 2: unique NON-GENERIC compiled-stem match ONLY (generic stems NEVER prove identity! Kills R6 P1-07)
        if chosen_key is None and artifact_stem and not comp_hash:
            if (not is_compiled_field) or (artifact_stem.lower() not in _GENERIC_STEMS):
                stem_field = "compiled_stems" if is_compiled_field else "source_stems"
                stem_hits = [
                    k for k in compat_keys if artifact_stem in variants[k].get(stem_field, ())
                ]
                if len(stem_hits) == 1:
                    chosen_key = stem_hits[0]
                elif len(stem_hits) > 1:
                    self.ambiguous = True
                    self._warnings.append(
                        f"Ambiguous artifact stem {artifact_stem!r} matching {len(stem_hits)} variants of {kname}; keeping unlinked."
                    )

        # Priority 3: unambiguous single-variant directory (subject to unified compiled-identity gate below!)
        if (
            chosen_key is None
            and not comp_hash
            and len(same_scope_all) == 1
            and len(compat_keys) == 1
        ):
            chosen_key = compat_keys[0]
        elif chosen_key is None and not comp_hash and len(same_scope_all) >= 2 and compat_keys:
            self.ambiguous = True
            self._warnings.append(
                f"Ambiguous attachment for {artifact_path or field_to_set} ({kname}@{a_norm or 'any'}): "
                f"{len(same_scope_all)} variants exist in {rdir or '.'} without matching hash/non-generic compiled stem; preserved as unlinked variant."
            )

        # Unified Post-Selection Compiled-Identity Gate across ALL priority tiers:
        # Joining TWO compiled artifacts without a matching compilation hash REQUIRES a shared non-generic stem!
        if chosen_key is not None and is_compiled_field and not matched_by_hash:
            cand_v = variants[chosen_key]
            regs_conflict = bool(
                regs_hint is not None
                and cand_v.get("compiled_regs") is not None
                and int(cand_v["compiled_regs"]) != int(regs_hint)
            )
            cand_has_compiled = any(
                cand_v.get(cf) is not None
                for cf in ("triton_metadata", "ptxas_entry", "sass_audit", "ptx_audit")
            )
            cand_compiled_stems = list(cand_v.get("compiled_stems") or ())
            specific_cand_stems = [
                str(cs) for cs in cand_compiled_stems if str(cs).lower() not in _GENERIC_STEMS
            ]
            is_generic_incoming = (not artifact_stem) or (artifact_stem.lower() in _GENERIC_STEMS)
            stem_conflict = bool(
                cand_has_compiled
                and (
                    is_generic_incoming
                    or not specific_cand_stems
                    or artifact_stem not in specific_cand_stems
                )
            )
            if regs_conflict:
                self.ambiguous = True
                self._warnings.append(
                    f"Refused to attach {artifact_path or field_to_set} (regs={regs_hint}) to {cand_v['variant_id']} "
                    f"(compiled_regs={cand_v['compiled_regs']}): register mismatch indicates distinct compilation."
                )
                chosen_key = None
            elif stem_conflict:
                self.ambiguous = True
                self._warnings.append(
                    f"Refused to cross-splice compiled artifact {artifact_stem!r} with {cand_v['variant_id']} "
                    f"(compiled_stems={specific_cand_stems!r}) without matching hash or shared non-generic stem."
                )
                chosen_key = None

        if chosen_key is not None:
            if a_norm and chosen_key[1] == "":
                v_out = self._promote_stub(chosen_key, a_norm)
            else:
                v_out = variants[chosen_key]
            self._record_artifact(
                v_out, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field
            )
            return v_out

        seq_idx = 0
        while (rdir, a_norm, kname, seq_idx) in variants:
            seq_idx += 1
        v_new = self._new_variant(rdir, a_norm, kname, seq_idx)
        if (
            not comp_hash
            and len(same_scope_all) >= 1
            and field_to_set in ("ptxas_entry", "sass_audit", "ptx_audit")
        ):
            v_new["attachment_ambiguous"] = True
            self.ambiguous = True
        self._record_artifact(
            v_new, artifact_path, artifact_stem, comp_hash, is_compiled=is_compiled_field
        )
        return v_new
