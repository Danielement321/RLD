"""Opt-in HF/lm-eval decoding acceleration; checkpoint source and weights stay intact.

Run: python scripts/ouro_fast_eval.py run --model ouro_fast --model_args ...
Only single-token greedy decoding with final-loop output uses CUDA graphs.
Prefill, stopping, tokenization, scoring, and other generation modes remain HF.
"""
import functools
import importlib
import logging
import math
import os
import time
from pathlib import Path

import torch
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM
from transformers.modeling_outputs import CausalLMOutputWithPast

LOG = logging.getLogger('lm_eval.ouro_fast')


class DecodeGraph:
    """One batch's fixed-address KV buffers, indexed by (loop, layer).

    Unwritten capacity is zero initialized and masked. Every configured loop is
    executed using the checkpoint's original forward and adaptive update rule.
    """

    def __init__(self, model, old_cache, capacity, inputs):
        self.model = model
        module = importlib.import_module(type(model).__module__)
        base_cache = module.UniversalTransformerCache
        self.capacity = capacity
        self.length = int(old_cache.get_seq_length())
        self.batch_size = inputs['input_ids'].shape[0]
        self.device = inputs['input_ids'].device
        class StaticOuroCache(base_cache):
            # Define methods on the class: assigning bound methods to an instance
            # would create a reference cycle retaining a large GPU cache.
            def update(cache_self, key, value, layer_idx, cache_kwargs=None):
                position = cache_kwargs['cache_position']
                cache_self.key_cache[layer_idx].index_copy_(2, position, key)
                cache_self.value_cache[layer_idx].index_copy_(2, position, value)
                return cache_self.key_cache[layer_idx], cache_self.value_cache[layer_idx]

            def get_seq_length(cache_self, layer_idx=0):
                return cache_self._decode_length

        cache = StaticOuroCache(model.config.total_ut_steps * model.config.num_hidden_layers)
        cache.key_cache = []
        cache.value_cache = []
        cache._decode_length = self.length
        self.cache = cache
        expected = model.model.total_ut_steps * len(model.model.layers)
        if hasattr(old_cache, 'key_cache'):
            entries = [(old_cache.key_cache[i], old_cache.value_cache[i]) for i in range(expected)]
        else:
            entries = [(layer.keys, layer.values) for layer in old_cache.layers]
        if len(entries) != expected:
            raise ValueError(f'Expected {expected} loop/layer cache entries, got {len(entries)}')
        # Release each source allocation after migration, bounding peak memory.
        for i in range(expected):
            key, value = entries[i]
            if key.shape[2] != self.length:
                raise ValueError('All loop/layer cache lengths must agree')
            shape = (*key.shape[:2], capacity, key.shape[-1])
            new_key = torch.zeros(shape, dtype=key.dtype, device=key.device)
            new_value = torch.zeros(shape, dtype=value.dtype, device=value.device)
            new_key[:, :, :self.length].copy_(key)
            new_value[:, :, :self.length].copy_(value)
            cache.key_cache.append(new_key)
            cache.value_cache.append(new_value)
            if hasattr(old_cache, 'key_cache'):
                old_cache.key_cache[i] = old_cache.value_cache[i] = None
            else:
                old_cache.layers[i].keys = old_cache.layers[i].values = None
            entries[i] = None
        del entries, key, value
        self.input_ids = torch.empty_like(inputs['input_ids'])
        self.position_ids = torch.empty((self.batch_size, 1), dtype=torch.long, device=self.device)
        self.cache_position = torch.empty((1,), dtype=torch.long, device=self.device)
        self.mask = torch.zeros((self.batch_size, 1, 1, capacity), dtype=torch.bool, device=self.device)
        self.copy_inputs(inputs)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.run_forward()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self.run_forward()
        self.capture_seconds = time.perf_counter() - started
        LOG.info('Ouro decode graph: batch=%d capacity=%d loops=%d capture=%.3fs',
                 self.batch_size, capacity, model.model.total_ut_steps, self.capture_seconds)

    def copy_inputs(self, inputs):
        self.input_ids.copy_(inputs['input_ids'])
        position = inputs.get('cache_position')
        if position is None:
            self.cache_position.fill_(self.length)
        else:
            self.cache_position.copy_(position)
        position_ids = inputs.get('position_ids')
        if position_ids is None:
            self.position_ids.copy_(self.cache_position.expand(self.batch_size, 1))
        else:
            self.position_ids.copy_(position_ids)
        attention_mask = inputs.get('attention_mask')
        self.mask.zero_()
        if attention_mask is None:
            self.mask[..., :self.length + 1] = True
        else:
            self.mask[:, 0, 0, :attention_mask.shape[1]].copy_(attention_mask)

    def run_forward(self):
        outputs, _, _ = self.model.model(
            input_ids=self.input_ids,
            position_ids=self.position_ids,
            cache_position=self.cache_position,
            attention_mask={'full_attention': self.mask},
            past_key_values=self.cache,
            use_cache=True,
        )
        # Graph capture is enabled only when the final loop supplies the logits.
        return self.model.lm_head(outputs.last_hidden_state)

    def replay(self, inputs):
        if self.length >= self.capacity:
            raise ValueError('Generation exceeded the configured graph KV capacity')
        self.copy_inputs(inputs)
        self.graph.replay()
        self.length += 1
        self.cache._decode_length = self.length
        return CausalLMOutputWithPast(logits=self.logits, past_key_values=self.cache)


class OuroGraphRuntime:
    def __init__(self, model, max_capacity=2048):
        self.model = model
        self.max_capacity = int(max_capacity)
        self.state = None
        self.capacity = 0
        self.active = False
        self.original_forward = model.forward
        original = self.original_forward

        @functools.wraps(original)
        def forward(*args, **kwargs):
            ids = kwargs.get('input_ids', args[0] if args else None)
            cache = kwargs.get('past_key_values')
            if (not self.active or ids is None or ids.shape[1] != 1
                    or cache is None or cache.get_seq_length() == 0
                    or kwargs.get('labels') is not None):
                return original(*args, **kwargs)
            values = dict(kwargs, input_ids=ids)
            if self.state is None:
                self.state = DecodeGraph(model, cache, self.capacity, values)
            return self.state.replay(values)

        model.forward = forward

    def begin(self, max_length, generation_kwargs, batch_size=1):
        self.end()
        threshold = self.model.early_exit_threshold
        step = self.model.early_exit_step
        final_output = (step == self.model.model.total_ut_steps - 1 or
                        (step is None and isinstance(threshold, (float, int)) and threshold >= 1.0
                         and getattr(self.model, '_force_final_loop_at_unit_threshold', False)))
        capacity = math.ceil(max_length / 64) * 64
        self.active = bool(
            final_output and not self.model.training
            and self.model.config._attn_implementation == 'sdpa'
            and not self.model.model.has_sliding_layers
            and self.model.device.type == 'cuda'
            and capacity <= self.max_capacity
            and not int(os.environ.get('OURO_ADAPTIVE_TRACE', '0'))
            and not generation_kwargs.get('do_sample', False)
            and generation_kwargs.get('num_beams', 1) == 1
            and not generation_kwargs.get('output_hidden_states', False)
            and not generation_kwargs.get('output_attentions', False)
            and generation_kwargs.get('cache_implementation') is None
            and not generation_kwargs.get('use_weighted_exit', False)
            and generation_kwargs.get('exit_at_step', step) == step
            and generation_kwargs.get('exit_threshold', threshold) == threshold
        )
        if self.active:
            config = self.model.config
            cache_bytes = (2 * batch_size * capacity * self.model.model.total_ut_steps
                           * config.num_hidden_layers * config.num_key_value_heads
                           * config.head_dim * self.model.dtype.itemsize)
            free, _ = torch.cuda.mem_get_info(self.model.device)
            reusable = (torch.cuda.memory_reserved(self.model.device)
                        - torch.cuda.memory_allocated(self.model.device))
            # Leave room for prefill activations, graph workspace, and logits.
            if cache_bytes > 0.85 * (free + reusable):
                LOG.warning('Graph KV capacity needs %.1f GiB; using dynamic HF cache',
                            cache_bytes / 2**30)
                self.active = False
        self.capacity = capacity
        if not self.active:
            LOG.info('Ouro graph conditions not met; using original HF generation')

    def end(self):
        self.active = False
        self.state = None


class LocalCheckpointInfo:
    """A local directory is not a Hub repo, even if its name has one slash."""
    def get_model_info(self):
        if (isinstance(self.pretrained, (str, os.PathLike))
                and Path(self.pretrained).is_dir()
                and (not self.peft or Path(self.peft).is_dir())
                and (not self.delta or Path(self.delta).is_dir())):
            info = dict(model_num_parameters=self._model.num_parameters(),
                        model_dtype=self._model.dtype, model_revision=self.revision,
                        model_sha='')
            if self.peft:
                info['peft_sha'] = ''
            if self.delta:
                info['delta_sha'] = ''
            return info
        return super().get_model_info()


@register_model('ouro_hf')
class OuroHFLM(LocalCheckpointInfo, HFLM):
    """HF inference with adapter deserialization on CPU before device placement."""
    def _create_model(self, *args, peft=None, delta=None, early_exit_step=None, **kwargs):
        if peft and delta:
            raise ValueError("Cannot use both 'peft' and 'delta' options at the same time")
        super()._create_model(*args, peft=None, delta=delta, **kwargs)
        if early_exit_step is not None:
            # The official Ouro configs can omit this field despite supporting it.
            self._model.config.early_exit_step = early_exit_step
            self._model.early_exit_step = early_exit_step
        if peft:
            from peft import PeftModel
            if self._model.config.vocab_size != len(self.tokenizer):
                self._model.resize_token_embeddings(len(self.tokenizer))
            # A generic 'cuda' safetensors load can stage tensors on GPU 0,
            # requiring peer copies to other ranks. Read on CPU instead so
            # every replica receives the original adapter tensors directly.
            self._model = PeftModel.from_pretrained(
                self._model, peft, revision=kwargs.get('revision', 'main'),
                torch_device='cpu',
            )


@register_model('ouro_fast')
class FastOuroHFLM(OuroHFLM):
    def __init__(self, *args, graph_max_capacity=2048, **kwargs):
        super().__init__(*args, **kwargs)
        # PEFT wraps Ouro in PeftModel -> LoraModel -> OuroForCausalLM.
        # Attach the graph to Ouro itself so cache/layer access stays valid.
        # Its Linear layers still contain the active LoRA adapters; no merge
        # or extra checkpoint is needed, and HF uses the same adapter weights.
        graph_model = self.model.get_base_model() if self.peft else self.model
        self.ouro_runtime = OuroGraphRuntime(graph_model, graph_max_capacity)

    def _model_generate(self, context, max_length, stop, **generation_kwargs):
        graph_length = max_length
        if generation_kwargs.get('max_new_tokens') is not None:
            graph_length = max(max_length, context.shape[1] + int(generation_kwargs['max_new_tokens']))
        self.ouro_runtime.begin(graph_length, generation_kwargs, context.shape[0])
        try:
            with torch.inference_mode():
                return super()._model_generate(context, max_length, stop, **generation_kwargs)
        finally:
            self.ouro_runtime.end()


_DP_WORKER = None


def _init_dp_worker(device_queue, worker_kwargs, worker_backend):
    global _DP_WORKER
    device = device_queue.get()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.cuda.set_device(device)
    worker_class = FastOuroHFLM if worker_backend == 'ouro_fast' else OuroHFLM
    _DP_WORKER = worker_class(**worker_kwargs, device=f'cuda:{device}')


def _run_dp_batch(batch):
    from lm_eval.api.instance import Instance
    requests = [Instance(request_type='generate_until', doc={}, arguments=args, idx=0)
                for args in batch]
    return _DP_WORKER.generate_until(requests, disable_tqdm=True)


@register_model('ouro_fast_dp')
class FastOuroDataParallel(OuroHFLM):
    """Distribute whole HF batches, preserving single-GPU padding and ordering.

    GPU workers have independent model/cache replicas. Only prompts and decoded
    strings cross process queues; no GPU collectives or peer access are needed.
    The CPU coordinator's model is used solely for HF metadata and tokenizer.
    """
    def __init__(self, pretrained, dp_devices='0:1', worker_backend='ouro_fast',
                 graph_max_capacity=2048, **kwargs):
        if int(os.environ.get('WORLD_SIZE', '1')) != 1:
            raise ValueError('ouro_fast_dp manages its own GPU workers; do not use accelerate/torchrun')
        if worker_backend not in ('ouro_fast', 'hf'):
            raise ValueError('worker_backend must be ouro_fast or hf')
        self.dp_devices = [int(x) for x in str(dp_devices).split(':')]
        if (not self.dp_devices or min(self.dp_devices) < 0
                or len(set(self.dp_devices)) != len(self.dp_devices)):
            raise ValueError('dp_devices must contain distinct visible CUDA device indices')
        if max(self.dp_devices) >= torch.cuda.device_count():
            raise ValueError('dp_devices must index CUDA_VISIBLE_DEVICES')
        kwargs.pop('device', None)
        if kwargs.get('parallelize') or kwargs.get('tp_plan'):
            raise ValueError('Data parallel workers require one complete model per GPU')
        self.worker_kwargs = dict(pretrained=pretrained, **kwargs)
        self.worker_backend = worker_backend
        if worker_backend == 'ouro_fast':
            self.worker_kwargs['graph_max_capacity'] = graph_max_capacity
        super().__init__(pretrained=pretrained, device='cpu', **kwargs)
        if self.batch_size == 'auto':
            raise ValueError('Use a fixed per-GPU batch_size for reproducible whole-batch scheduling')

    def generate_until(self, requests, disable_tqdm=False):
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp
        from lm_eval.models.utils import Collator
        from tqdm import tqdm
        if not requests:
            return []
        collator = Collator([r.args for r in requests],
            sort_fn=lambda x: (-len(self.tok_encode(x[0])), x[0]),
            group_by='gen_kwargs', group_fn=lambda x: x[1])
        batches = list(collator.get_batched(n=self.batch_size))
        ctx = mp.get_context('spawn')
        devices = ctx.Queue()
        for device in self.dp_devices:
            devices.put(device)
        results = [None] * len(batches)
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=len(self.dp_devices), mp_context=ctx,
                initializer=_init_dp_worker,
                initargs=(devices, self.worker_kwargs, self.worker_backend)) as pool:
            futures = {pool.submit(_run_dp_batch, batch): i for i, batch in enumerate(batches)}
            with tqdm(total=len(requests), disable=disable_tqdm,
                      desc='Ouro whole-batch data parallel') as progress:
                for future in as_completed(futures):
                    idx = futures[future]
                    results[idx] = future.result()
                    for (context, gen_kwargs), answer in zip(batches[idx], results[idx], strict=True):
                        self.cache_hook.add_partial('generate_until', (context, gen_kwargs), answer)
                    progress.update(len(batches[idx]))
        LOG.info('Ouro DP generation including worker startup: %.3fs', time.perf_counter()-started)
        return collator.get_original([answer for batch in results for answer in batch])

    def loglikelihood(self, requests, disable_tqdm=False):
        raise NotImplementedError('Use ouro_fast or hf with accelerate for likelihood tasks')

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        raise NotImplementedError('Use ouro_fast or hf with accelerate for likelihood tasks')


if __name__ == '__main__':
    from lm_eval.__main__ import cli_evaluate
    cli_evaluate()
