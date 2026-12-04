"""Qwen3-VL-4B backbone with pre-LLM visual-token compression.

The compression happens once, right after the vision tower + projector, and the
same map is applied to every deepstack feature layer. The compressed sequence is
then rebuilt the way the official VidCom2 Qwen3-VL integration does it: drop the
pruned visual positions from inputs_embeds / position_ids / attention_mask and
keep the original M-RoPE positions of the survivors.

    python3 scripts/smoke.py     # equivalence check: R=1.0 must match model.generate
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from .tokens import Compressed, VisualTokens

# docs/DATA_DICTIONARY.md §4 — official blind-specific prompt, verbatim
PROMPT = (
    "I will provide you with a video each time and one question; These questions are all questions "
    "raised by the blind person in the video from his own first-person perspective in the current scene. "
    "Your task is to answer the blind person's question which was posed in the last frame of the video. "
    "The answer needs to be based on the content of the picture and the objective characteristics that "
    "the blind person cannot see. If the question cannot be answered, you can say I don't know. "
    "Do not include Chinese characters in your response. The question is: {question}"
)


@dataclass
class Timing:
    t_encode_ms: float = 0.0      # T1 - T0 (vision tower)
    t_compress_ms: float = 0.0    # T2 - T1 (method)
    t_prefill_ms: float = 0.0     # T3 - T2 (LLM prefill up to first token)
    ttft_ms: float = 0.0          # T3 - T0
    e2e_ms: float = 0.0           # T4 - T0
    n_in: int = 0
    n_out: int = 0
    n_frames: int = 0
    peak_mem_gb: float = 0.0

    def as_dict(self) -> Dict:
        return dict(self.__dict__)


class Backbone:
    def __init__(self, model_path: str, device: str = "cuda:0",
                 max_pixels: int = 256 * 32 * 32, min_pixels: int = 4 * 32 * 32,
                 dtype=torch.bfloat16, attn: Optional[str] = None):
        from transformers import AutoProcessor, AutoModelForImageTextToText

        self.device = torch.device(device)
        self.max_pixels = int(max_pixels)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        for proc_name in ("image_processor", "video_processor"):
            proc = getattr(self.processor, proc_name, None)
            if proc is None or not hasattr(proc, "size"):
                continue
            proc.size.longest_edge = int(max_pixels)
            proc.size.shortest_edge = int(min_pixels)
            if hasattr(proc, "do_sample_frames"):
                proc.do_sample_frames = False      # frames are chosen by PROTOCOL §2, not by fps
            if hasattr(proc, "max_frames"):
                proc.max_frames = 10_000
            if hasattr(proc, "cap_pixels_per_frame"):
                proc.cap_pixels_per_frame = False

        kw = {"attn_implementation": attn} if attn else {}
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=dtype, device_map=device, trust_remote_code=True, **kw)
        self.model.eval()
        self.video_token_id = int(self.model.config.video_token_id)
        self.merge = int(getattr(self.model.model.visual, "spatial_merge_size", 2))
        gen = self.model.generation_config
        eos = gen.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        self.eos_ids.discard(None)

    # ------------------------------------------------------------------ input
    def prepare(self, frames: Sequence, question: str) -> Dict[str, torch.Tensor]:
        # Qwen3-VL's video resize treats max_pixels as the budget for ALL frames
        # (smart_resize divides it by num_frames), so scale it to keep the per-frame
        # cap at PROTOCOL §3's 256 visual tokens.
        vp = getattr(self.processor, "video_processor", None)
        if vp is not None and hasattr(vp, "size"):
            vp.size.longest_edge = int(self.max_pixels) * max(1, len(frames))
        messages = [{
            "role": "user",
            "content": [{"type": "video", "video": list(frames)},
                        {"type": "text", "text": PROMPT.format(question=question)}],
        }]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
        return {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}

    def to_device(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) for k, v in inputs.items()}

    # ----------------------------------------------------------------- encode
    def encode(self, inputs: Dict[str, torch.Tensor]) -> VisualTokens:
        """Vision tower + projector. N_i comes from the processor grid, per PROTOCOL §3."""
        grid = inputs["video_grid_thw"]
        with torch.inference_mode():
            vis = self.model.model.visual(
                inputs["pixel_values_videos"].to(self.model.dtype),
                grid_thw=grid, return_dict=True)
        feats = vis.pooler_output
        per_group = int(grid[0, 1] * grid[0, 2] // (self.merge * self.merge))
        tpf = [per_group] * int(grid[:, 0].sum().item())
        assert sum(tpf) == feats.shape[0], (sum(tpf), feats.shape)
        return VisualTokens(feats=feats, tokens_per_frame=tpf, grid_thw=grid,
                            deepstack=vis.deepstack_features, meta={"grid": grid.tolist()})

    # --------------------------------------------------------------- assemble
    def _assemble(self, inputs: Dict[str, torch.Tensor], tokens: VisualTokens,
                  comp: Compressed):
        input_ids = inputs["input_ids"][0]
        is_vis = input_ids == self.video_token_id
        vid_pos = is_vis.nonzero(as_tuple=False).squeeze(-1)
        if vid_pos.numel() != tokens.n:
            raise ValueError(f"placeholder mismatch: {vid_pos.numel()} vs {tokens.n}")

        # one anchor position per output token (merging methods collapse several inputs)
        anchors = (comp.proj.argmax(dim=1) if comp.proj is not None
                   else comp.keep_idx.to(torch.long))
        anchors, order_rows = torch.sort(anchors)
        feats = comp.feats[order_rows]
        proj = comp.proj[order_rows] if comp.proj is not None else None

        keep_pos = vid_pos[anchors]
        text_pos = (~is_vis).nonzero(as_tuple=False).squeeze(-1)
        new_order = torch.cat([text_pos, keep_pos]).sort().values
        is_new_vis = (input_ids[new_order] == self.video_token_id)

        embeds = self.model.get_input_embeddings()(inputs["input_ids"])[0][new_order]
        embeds[is_new_vis] = feats.to(embeds.dtype)

        pos_ids = self.model.model.compute_3d_position_ids(
            input_ids=inputs["input_ids"], inputs_embeds=None,
            video_grid_thw=inputs["video_grid_thw"],
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs.get("mm_token_type_ids"))
        pos_ids = pos_ids[:, :, new_order]

        if comp.proj is not None:
            deep = [(proj @ layer.to(torch.float32)).to(feats.dtype)
                    for layer in tokens.deepstack]
        else:
            deep = [layer[anchors] for layer in tokens.deepstack]

        mask = is_new_vis.view(1, -1)
        s_new = int(new_order.numel())
        delta = int(pos_ids[0, 0].max().item()) + 1 - s_new
        return embeds.unsqueeze(0), pos_ids, mask, deep, delta

    # --------------------------------------------------------------- run one
    def run(self, frames: Sequence, question: str, method=None, ctx: Optional[Dict] = None,
            max_new_tokens: int = 128, qid: Optional[str] = None) -> Dict:
        """Full path for one sample, timed per PROTOCOL §5.

        T0 processor starts, T1 vision tower done, T2 compression done,
        T3 first token, T4 last token. dense (method=None) goes through generate().
        """
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inputs = self.to_device(self.prepare(frames, question))
        torch.cuda.synchronize()
        t_proc = time.perf_counter()

        tokens = self.encode(inputs)
        tokens.meta["qid"] = qid          # qid-keyed controls (E2) need this
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if method is None:                                  # dense: keep everything, same timed path
            from .tokens import compress_by_selection
            comp = compress_by_selection(tokens, torch.arange(tokens.n, device=tokens.feats.device))
        else:
            comp = method.compress(tokens, ctx)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        embeds, pos_ids, mask, deep, delta = self._assemble(inputs, tokens, comp)
        attn = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=self.device)

        with torch.inference_mode():
            out = self.model.model.language_model(
                input_ids=None, attention_mask=attn, position_ids=pos_ids,
                past_key_values=None, inputs_embeds=embeds, use_cache=True,
                visual_pos_masks=mask, deepstack_visual_embeds=deep)
            logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])
            ids = [int(logits[:, -1].argmax(-1).item())]
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            past, step = out.past_key_values, 1
            while len(ids) < max_new_tokens and ids[-1] not in self.eos_ids:
                pos = torch.full((3, 1, 1), embeds.shape[1] + step - 1 + delta,
                                 dtype=torch.long, device=self.device)
                out = self.model.model.language_model(
                    input_ids=torch.tensor([[ids[-1]]], device=self.device),
                    attention_mask=None, position_ids=pos, past_key_values=past,
                    inputs_embeds=None, use_cache=True)
                past = out.past_key_values
                logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])
                ids.append(int(logits[:, -1].argmax(-1).item()))
                step += 1
            torch.cuda.synchronize()
            t4 = time.perf_counter()

        return {
            "text": self.processor.tokenizer.decode(ids, skip_special_tokens=True),
            "n_new_tokens": len(ids),
            "timing": Timing(
                t_encode_ms=(t1 - t_proc) * 1000,
                t_compress_ms=(t2 - t1) * 1000,
                t_prefill_ms=(t3 - t2) * 1000,
                ttft_ms=(t3 - t0) * 1000,
                e2e_ms=(t4 - t0) * 1000,
                n_in=tokens.n, n_out=int(comp.feats.shape[0]),
                n_frames=tokens.num_frames,
                peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9),
        }