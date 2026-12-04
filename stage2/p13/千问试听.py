"""Describe a 48 kHz candidate without its title or metadata (optional research tool)."""
import argparse
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wav", type=Path)
    cli.add_argument("--model", type=Path, default=Path("models/captioner"))
    args = cli.parse_args()
    import json
    import torch
    import soundfile as sf
    from qwen_omni_utils import process_mm_info
    from transformers import BitsAndBytesConfig, Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor

    snapshot = args.model.resolve()
    if json.loads((snapshot / "config.json").read_bytes()).get("enable_audio_output") is not False:
        raise ValueError("Use the pinned text-only Captioner checkpoint")
    info = sf.info(str(args.wav))
    if info.samplerate != 48000 or info.frames < 1:
        raise ValueError("Expected a nonempty 48 kHz master")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 36 * 2**30:
        raise RuntimeError("This INT8 reference requires at least 36 GiB of free CUDA memory")
    processor = Qwen3OmniMoeProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_has_fp16_weight=False,
                                              llm_int8_enable_fp32_cpu_offload=False),
    ).eval()
    path = str(args.wav.resolve())
    content = [{"role": "user", "content": [{"type": "audio", "audio": path}]}]
    prompt = processor.apply_chat_template(content, add_generation_prompt=True, tokenize=False)
    if path in prompt or args.wav.name in prompt:
        raise ValueError("Filename leaked into the model prompt")
    audio, image, video = process_mm_info(content, use_audio_in_video=False)
    rate = processor.feature_extractor.sampling_rate
    if len(audio) != 1 or image or video or rate != 16000 or abs(audio[0].size - info.frames * rate / 48000) > 1:
        raise ValueError("Audio-only input or source clock mismatch")
    inputs = processor(text=prompt, audio=audio, return_tensors="pt", padding=True, use_audio_in_video=False)
    inputs = inputs.to(model.device).to(model.dtype)
    with torch.inference_mode():
        text, wave = model.generate(**inputs, return_audio=False, thinker_return_dict_in_generate=True,
                                    thinker_max_new_tokens=1024, thinker_eos_token_id=151645)
    if wave is not None:
        raise ValueError("Unexpected generated audio")
    ids = text.sequences[:, inputs["input_ids"].shape[1]:]
    print(processor.batch_decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])


if __name__ == "__main__":
    main()
