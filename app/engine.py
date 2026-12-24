"""The model: VoxCPM2 on the nanovllm-voxcpm engine (https://github.com/a710128/nanovllm-voxcpm, MIT).

One engine process per GPU, started from this API process and reached over a queue. The engine batches
continuously: every step it advances all running sequences by one audio patch (0.16 s at 48 kHz), admits waiting
requests into the batch, decodes the new patches to waveform and hands each request its chunk. So a request joins
the batch at the next step instead of waiting for a batch to finish, and audio streams out as it is generated.

Nothing heavy is imported until `start()`: the module imports anywhere, the engine needs CUDA and flash-attn.
"""
import logging
import time


class EngineDead(RuntimeError):
    """The engine's worker process is gone; this API process cannot generate again without a restart."""


class Engine:
    def __init__(self):
        self.pool = None
        self.info = None          # {'sample_rate': 48000, 'encoder_sample_rate': 16000, 'patch_size': 4, ...}
        self.ready = False
        self.dead = False
        self.loras = {}           # checkpoint dir -> registered name

    @property
    def sample_rate(self) -> int:
        return int(self.info['sample_rate'])

    async def start(self, model, devices, max_num_seqs, max_num_batched_tokens, max_model_len,
                    gpu_memory_utilization, inference_timesteps, enforce_eager, max_loras, max_lora_rank):
        from nanovllm_voxcpm import VoxCPM
        kw = {}
        if max_loras > 0:
            from nanovllm_voxcpm.models.voxcpm2.config import LoRAConfig
            kw['lora_config'] = LoRAConfig(max_loras=max_loras, max_lora_rank=max_lora_rank)
        t0 = time.time()
        self.pool = VoxCPM.from_pretrained(
            model=model, devices=list(devices), max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization, inference_timesteps=inference_timesteps,
            enforce_eager=enforce_eager, **kw)
        await self.pool.wait_for_ready()
        self.info = dict(await self.pool.get_model_info())
        self.ready = True
        logging.info(f'engine ready in {time.time() - t0:.0f} s: {model} on GPU {list(devices)}, {self.info}')

    async def stop(self):
        self.ready = False
        if self.pool is not None:
            await self.pool.stop()

    async def register_lora(self, path: str) -> str:
        """Register a LoRA checkpoint directory (lora_weights.safetensors + lora_config.json) once; its name."""
        if path not in self.loras:
            name = f'lora{len(self.loras)}'
            await self.pool.register_lora(name, path)
            self.loras[path] = name
            logging.info(f'engine: LoRA {name} = {path}')
        return self.loras[path]

    async def encode(self, audio: bytes, fmt: str = 'wav') -> bytes:
        """An audio file's bytes -> the model's latents for it (a prompt or a reference)."""
        return await self.pool.encode_latents(audio, fmt)

    async def generate(self, text, *, lora=None, prompt_latents=None, prompt_text='', ref_latents=None,
                       max_len=2000, temperature=1.0, cfg_value=2.0, seed=None):
        """Yield float32 chunks at `sample_rate` as the engine produces them. Closing the generator early (a client
        that hung up) cancels the sequence in the engine."""
        gen = self.pool.generate(
            target_text=text, prompt_latents=prompt_latents, prompt_text=prompt_text or '',
            max_generate_length=max_len, temperature=temperature, cfg_value=cfg_value,
            ref_audio_latents=ref_latents, lora_name=lora, seed=seed)
        try:
            async for chunk in gen:
                yield chunk
        except Exception as e:
            if type(e).__name__ == 'WorkerDiedError':
                self.dead = True
                raise EngineDead(str(e)) from e
            raise
        finally:
            await gen.aclose()
